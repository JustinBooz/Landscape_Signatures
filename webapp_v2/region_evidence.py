"""Publish compact evidence from verified region receipts; never fit new maps.

The comparison changes analytical lattice spacing, not the map's display dots.
Diagnostic verification is bound to each named hierarchy and its saved test
cuts. It must not be inherited by other cities, scales or local refits.
"""
from pathlib import Path
import hashlib
import html
import json
import statistics
import unicodedata
from urllib.parse import urlencode

ROOT = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')
HANDOFF = ROOT / 'PRIMARY_COMPLETE_WEBSITE_HANDOFF.json'
RESOLUTION_SHA = '0c49ea79dab49b79d3de7792781a56321a2a3c8cb3a942e28301a21344c5af71'
DIAGNOSTIC_ID = 'city-zurich/adaptive_00030'
DIAGNOSTIC_HANDOFF = ROOT/'diagnostic_handoffs/DIAGNOSTIC_HANDOFF_20261010T084745Z.json'
DIAGNOSTIC_HANDOFF_SHA = '2b4f9299e5a9d35015607bfae041b12b4b88751ecc069d168b8d359ed4b6f3be'
FAMILIES = {
    'bootstrap': ('Reweight geographic blocks', '#74cbd6'),
    'source_removal': ('Remove one image source', '#f4bd62'),
    'source_reweight': ('Give sources equal weight', '#df94cb'),
    'coordinate_standardization': ('Rescale model coordinates', '#a8c88c'),
}


def _read(path, expected=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected:
        assert digest == expected, f'Changed verified evidence: {path}'
    return json.loads(raw), digest


def _receipt_hash(receipt, path):
    return receipt['hashes'][str(path)]['sha256']


def _diagnostic(entry, index, sources):
    """Summarise retained diagnostic outputs, including missing denominators."""
    import numpy as np
    import pandas as pd
    map_id = f'{entry["scope"]}/{entry["family"]}_{entry["level"]:05d}'
    meta = next(row for row in index['maps'] if row['id'] == map_id)
    assert meta['diagnostics_verification_sha256'] == entry['diagnostics_verification_sha256']
    verified, digest = _read(entry['diagnostics_verification'], entry['diagnostics_verification_sha256'])
    production, production_sha = _read(entry['diagnostics_receipt'], entry['diagnostics_receipt_sha256'])
    assert verified['complete'] and production['model'] == verified['model'] == index['model']
    assert production['job'] == verified['job'] == {
        'scope': entry['scope'], 'family': entry['family'], 'level': entry['level']}
    cuts = production['K']
    assert cuts == entry['tested_cuts'] == meta['diagnostics_metadata']['verified_cuts']
    assert cuts == ([5, 10, 20, 50, 100] if entry['scope'] == 'national' else [5, 10, 20, 50, 100, 200, 500])
    assert production['variants'] == entry['variant_summary']
    retained = {row['variant']: row for row in production['variants']}
    checked = {row['name']: row for row in verified['verified_variants']}
    assert len(retained) == len(production['variants']) and len(checked) == len(verified['verified_variants'])
    assert retained.keys() == checked.keys() and verified['checks']['all_expected_variants'] is True
    assert meta['diagnostics_metadata']['verified_variant_count'] == len(retained)
    for name, row in retained.items():
        assert (row['family'], row['valid_cells'], len(row['agreement_mean'])) == (
            checked[name]['family'], checked[name]['valid_cells'], checked[name]['cuts'])
    families = {}
    for family in FAMILIES:
        members = [row for row in production['variants'] if row['family'] == family]
        values = [row['agreement_mean'] for row in members]
        available = [row['valid_cells']/entry['cells'] for row in members]
        families[family] = {
            'variants': len(values), 'mean': [statistics.mean(v) for v in zip(*values)],
            'min': [min(v) for v in zip(*values)], 'max': [max(v) for v in zip(*values)],
            'available_fraction': {'mean': statistics.mean(available), 'min': min(available), 'max': max(available)},
        }
    directory = Path(entry['directory'])

    def checked_output(relative):
        path = directory/relative
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry['output_files'][relative]['sha256']
        return path

    split = {}
    for cut in cuts:
        table = pd.read_parquet(checked_output(f'diagnostics_v2/regions_K{cut:04d}.parquet'))
        r = table['split_half_raw_profile_r'].to_numpy()
        finite = np.isfinite(r)
        summary = production['split_half_raw_coordinate_correlation'][str(cut)]
        assert int(finite.sum()) == summary['finite_regions']
        missing_rows = table.loc[~finite]
        missing = []
        if len(missing_rows):
            half_counts = []
            for half in [0, 1]:
                with np.load(checked_output(f'diagnostics_v2/half_{half}_K{cut:04d}.npz'), allow_pickle=False) as data:
                    half_counts.append(data['valid_cells_per_region'])
            for _, row in missing_rows.iterrows():
                region = int(row['region'])
                missing.append({'region': region, 'cells': int(row['cells']), 'captures': float(row['captures']),
                    'half_available_cells': [int(h[region]) for h in half_counts],
                    'bootstrap_retention': float(row['stability'])})
        split[str(cut)] = {**summary, 'total_regions': cut, 'missing_regions': int((~finite).sum()),
                          'negative_regions': int((r[finite] < 0).sum()),
                          'below_half_regions': int((r[finite] < .5).sum()),
                          'no_local_capture_regions': int((table['captures'] == 0).sum()),
                          'missing_details': missing}
    sources[map_id+'/diagnostics_verification'] = digest
    sources[map_id+'/diagnostics_summary'] = production_sha
    return {'id': map_id, 'scope': entry['scope'], 'family': entry['family'],
        'name': meta['name'], 'core_bounds': meta.get('core_bounds'),
        'level': entry['level'], 'primary_cells': entry['cells'], 'analysis_spacing_m': entry['cell_m'],
        'cuts': cuts, 'variants': production['variants'], 'families': families, 'split_half': split,
        'variant_count': len(retained),
        'bootstrap': ('Multinomial resampling of 5 km blocks' if entry['scope'] == 'national'
                      else 'Positive exponential reweighting of 500 m blocks'),
        'verification_sha256': digest,
        'agreement_definition': 'For each primary region choose the variant region with most shared locations; count retained membership over all primary locations. Matching is many-to-one; missing variant locations count as zero.',
        'qualifications': verified['qualifications']}


def _exact_table(diagnostic):
    rows = []
    for pos, cut in enumerate(diagnostic['cuts']):
        cells = ''.join(f'<td>{100*diagnostic["families"][f]["available_fraction"]["mean"]:.2f}% / '
                        f'{100*diagnostic["families"][f]["mean"][pos]:.2f}%</td>' for f in FAMILIES)
        split = diagnostic['split_half'][str(cut)]
        median = 'Unavailable' if split['median_profile_r'] is None else f'{split["median_profile_r"]:.3f}'
        rows.append(f'<tr><th scope="row">{cut}</th>{cells}<td>{median}</td>'
                    f'<td>{split["finite_regions"]}/{cut}</td><td>{split["negative_regions"]} / {split["below_half_regions"]}</td>'
                    f'<td>{split["no_local_capture_regions"]}</td></tr>')
    return '<div class="table-wrap"><table><thead><tr><th>Regions</th><th>Block test</th><th>Source removal</th><th>Equal source weight</th><th>Coordinate rescaling</th><th>Median profile r</th><th>Finite profiles</th><th>r &lt; 0 / &lt; 0.5</th><th>No local captures</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def _setting_label(data, include_city=False):
    label = (f'{data["level"]:,} km' if data['family'] == 'gaussian'
             else f'{data["level"]:,} captures per estimate')
    return f'{data["name"]}: {label}' if include_city else label


def _map_link(data):
    if data['scope'] == 'national':
        e, n, width = 2660000, 1190000, 360
    else:
        x0, y0, x1, y1 = data['core_bounds']
        e, n, width = (x0+x1)/2, (y0+y1)/2, (x1-x0)/1000
    return '/#/atlas?'+urlencode({'layers': 'imagery,current-regions', 'm_region': data['id'],
        'm_cut': 20, 'e': e, 'n': n, 'width': width, 'ce': e, 'cn': n, 'cw': width})


def _setting_details(data):
    label = html.escape(_setting_label(data, data['scope'] != 'national'))
    anchor = 'checks-'+data['id'].replace('/', '-')
    city_attribute = '' if data['scope'] == 'national' else f' data-city-scope="{html.escape(data["scope"], quote=True)}"'
    return (f'<details id="{anchor}"{city_attribute}><summary>{label}: {len(data["cuts"])} tested region counts</summary>'
        f'<p>{data["primary_cells"]:,} primary {data["analysis_spacing_m"]} m analysis locations; '
        f'{data["variant_count"]} retained test variants: '
        f'{data["families"]["bootstrap"]["variants"]} block tests, '
        f'{data["families"]["source_removal"]["variants"]} source removals, '
        f'{data["families"]["source_reweight"]["variants"]} source-reweighting and '
        f'{data["families"]["coordinate_standardization"]["variants"]} coordinate-rescaling variants. '
        'Percentage pairs mean <strong>available estimates / retained membership</strong>.</p>'
        +_exact_table(data)+f'<p><a target="_top" href="{html.escape(_map_link(data), quote=True)}">Explore this exact setting →</a></p></details>')


def _summary_table(records, caption, include_city=False):
    rows = []
    for data in records:
        pos = data['cuts'].index(20)
        family = data['families']['bootstrap']
        anchor = 'checks-'+data['id'].replace('/', '-')
        label = html.escape(_setting_label(data, include_city))
        rows.append(f'<tr><th scope="row"><a href="#{anchor}">{label}</a></th><td>{data["primary_cells"]:,}</td>'
            f'<td>{100*family["available_fraction"]["mean"]:.2f}%</td><td>{100*family["mean"][pos]:.2f}%</td></tr>')
    return ('<div class="table-wrap"><table><caption>'+html.escape(caption)
        +'</caption><thead><tr><th>Setting</th><th>Primary locations</th><th>Available estimates</th>'
        '<th>Membership retained</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')


def _figures(out, resolution, diagnostic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np

    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 11,
                         'figure.facecolor': '#000000', 'axes.facecolor': '#000000',
                         'text.color': '#eeeeee', 'axes.labelcolor': '#eeeeee',
                         'xtick.color': '#cccccc', 'ytick.color': '#cccccc',
                         'axes.edgecolor': '#555555', 'savefig.facecolor': '#000000'})

    def save(fig, name):
        target = out / name
        fig.savefig(target, bbox_inches='tight', metadata={'Date': None})
        plt.close(fig)
        text = target.read_text().replace("'DejaVu Sans'", 'Areal,Arial,sans-serif')
        text = text.replace('<defs>', '<defs><style>@font-face{font-family:Areal;src:url(/assets/fonts/Areal.woff2)}</style>', 1)
        target.write_text(text)

    bandwidths = [x['bandwidth_km'] for x in resolution['bands']]
    cuts = [x['K'] for x in resolution['bands'][0]['comparisons']]
    values = np.array([[x['adjusted_rand'] for x in b['comparisons']]
                       for b in resolution['bands']])
    fig, ax = plt.subplots(figsize=(10, 6.8))
    graphic = ax.imshow(values, cmap='cividis', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cuts)), cuts)
    ax.set_yticks(range(len(bandwidths)), [str(x) for x in bandwidths])
    ax.set_xlabel('Number of regions', labelpad=12)
    ax.set_ylabel('Neighbourhood scale (km)', labelpad=12)
    for row in range(len(bandwidths)):
        for col in range(len(cuts)):
            value = values[row, col]
            ax.text(col, row, f'{value:.2f}', ha='center', va='center',
                    color='#111111' if value > .58 else '#ffffff')
    bar = fig.colorbar(graphic, ax=ax, pad=.035)
    bar.set_label('Adjusted Rand index · 1 means identical grouping')
    save(fig, 'grid-agreement.svg')

    fig, ax = plt.subplots(figsize=(10, 5.3))
    positions = np.arange(len(diagnostic['cuts']))
    for family, (label, colour) in FAMILIES.items():
        stats = diagnostic['families'][family]
        ax.plot(positions, stats['mean'], marker='o', markersize=4,
                color=colour, label=label, linewidth=2)
        if stats['variants'] > 1:
            ax.fill_between(positions, stats['min'], stats['max'],
                            color=colour, alpha=.14, linewidth=0)
    ax.set_xticks(positions, diagnostic['cuts'])
    ax.set_xlabel('Tested number of regions', labelpad=12)
    ax.set_ylabel('Membership retained', labelpad=12)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='#ffffff', alpha=.13)
    ax.legend(loc='lower left', frameon=False, fontsize=10)
    save(fig, 'zurich-checks.svg')


def package_region_evidence(stage):
    stage = Path(stage)
    handoff, handoff_sha = _read(HANDOFF)
    index = json.loads((stage/'atlas/region_explorer/index.json').read_text())
    assert handoff_sha == index['handoff_sha256'], 'Evidence and maps must use the same frozen inventory'
    assert handoff['model'] == index['model']
    resolution_path = Path(handoff['resolution_comparison']['verification'])
    assert handoff['resolution_comparison']['verification_sha256'] == RESOLUTION_SHA
    manifest, resolution_sha = _read(resolution_path, RESOLUTION_SHA)
    assert manifest['complete'] and manifest['model'] == index['model']
    bands = []
    sources = {'primary_handoff': handoff_sha, 'resolution_verification': resolution_sha}
    for entry in manifest['verified']:
        path = Path(entry['verification'])
        record, digest = _read(path, _receipt_hash(manifest, path))
        assert record['complete'] and record['model'] == index['model']
        checks = record['checks']
        bands.append({'bandwidth_km': entry['bandwidth_km'],
                      'comparisons': checks['independent_comparison_metrics'],
                      'support': checks['independent_support_areas']})
        sources[str(path.relative_to(ROOT))] = digest
    bands.sort(key=lambda row: row['bandwidth_km'])
    comparisons = [row for band in bands for row in band['comparisons']]
    assert len(bands) == 10 and len(comparisons) == 60
    ari = [row['adjusted_rand'] for row in comparisons]
    resolution = {
        'grid_spacing_m': [500, 1000], 'bands': bands,
        'adjusted_rand': {'minimum': min(ari), 'median': statistics.median(ari), 'maximum': max(ari)},
        'minimum_common_support_fraction': min(
            band['support'][key] for band in bands
            for key in ('common_fraction_of_fine_support', 'common_fraction_of_coarse_support')),
        'median_fine_to_best_coarse_disagreement': statistics.median(
            row['disagreement_fine_to_best_coarse'] for row in comparisons),
        'median_coarse_to_best_fine_disagreement': statistics.median(
            row['disagreement_coarse_to_best_fine'] for row in comparisons),
        'area_qualification': 'Supported rectangular analytical extent; not a Swiss land-area statistic.',
        'interpretation': 'Sensitivity to analytical grid spacing; does not establish boundary accuracy.',
    }

    diagnostic_handoff, diagnostic_handoff_sha = _read(DIAGNOSTIC_HANDOFF, DIAGNOSTIC_HANDOFF_SHA)
    assert diagnostic_handoff['primary_snapshot_sha256'] == handoff_sha
    assert index['diagnostic_handoff']['sha256'] == diagnostic_handoff_sha
    assert index['diagnostic_handoff']['primary_snapshot_sha256'] == handoff_sha
    assert diagnostic_handoff['model'] == index['model']
    sources['diagnostic_handoff'] = diagnostic_handoff_sha
    diagnostics = {_d['id']: _d for _d in (
        _diagnostic(entry, index, sources) for entry in diagnostic_handoff['verified_diagnostic_levels'])}
    assert sorted(diagnostics) == sorted(index['diagnostic_handoff']['verified_map_ids'])
    gaussian_entry = next(e for e in diagnostic_handoff['verified_diagnostic_levels']
                          if e['scope'] == 'national' and e['family'] == 'gaussian' and e['level'] == 1)
    gaussian_delivery, _ = _read(gaussian_entry['primary_verification'], gaussian_entry['primary_verification_sha256'])
    support_ref = gaussian_delivery['gaussian_support_qualification']
    support_audit, support_sha = _read(support_ref['path'], support_ref['sha256'])
    assert support_audit['model'] == index['model']
    sources['gaussian_support_convention'] = support_sha
    diagnostic = diagnostics[DIAGNOSTIC_ID]
    cuts, families = diagnostic['cuts'], diagnostic['families']
    evidence = {
        'generation': 'verified-current-region-evidence', 'model': index['model'],
        'primary_maps': handoff['verified_primary_count'],
        'unavailable_primary_settings': handoff['verified_unavailable_primary_count'],
        'verified_diagnostic_ids': list(diagnostics),
        'pending_primary_diagnostics': diagnostic_handoff['pending_available_primary_count'],
        'gaussian_support_qualification': 'Approximate peak-normalized effective recorded-capture support: truncated discrete Gaussian denominator multiplied by 2*pi*sigma_cells**2; not exact finite-kernel unit-peak normalization.',
        'gaussian_support_saved_label': support_audit['saved_support_label'],
        'resolution': resolution, 'diagnostic': diagnostic, 'diagnostics': diagnostics, 'source_sha256': sources,
        'scientific_payloads_changed': False,
    }
    # The report's map link is allowed only when that exact primary was packaged.
    meta = next(row for row in index['maps'] if row['id'] == DIAGNOSTIC_ID)
    assert meta.get('delivery_verified') is True
    x0, y0, x1, y1 = meta['core_bounds']
    zurich_link = '/#/atlas?' + urlencode({'layers': 'imagery,current-regions',
        'm_region': DIAGNOSTIC_ID, 'm_cut': 20, 'ce': (x0+x1)/2, 'cn': (y0+y1)/2,
        'cw': 15, 'e': (x0+x1)/2, 'n': (y0+y1)/2, 'width': 15})
    national_groups = {}
    for family in ['adaptive', 'gaussian']:
        records = sorted((d for d in diagnostics.values() if d['scope'] == 'national'
                          and d['family'] == family), key=lambda d: d['level'])
        national_groups[family] = records
    city_sort = lambda d: (unicodedata.normalize('NFKD', d['name']).casefold(), d['level'])
    cities = sorted((d for d in diagnostics.values() if d['scope'] != 'national'), key=city_sort)
    references = [d for d in cities if d['level'] == 30]
    additional = [d for d in cities if d['level'] != 30]
    primary_city_scopes = {m['scope'] for m in index['maps'] if m['scope'] != 'national'
                           and not m.get('local_extent_refit')}
    assert {d['scope'] for d in references} == primary_city_scopes
    national_count = sum(len(records) for records in national_groups.values())
    assert national_count == sum(m['scope'] == 'national' for m in index['maps'])
    assert len(diagnostics) == diagnostic_handoff['verified_diagnostic_count']
    evidence['city_reference_ids'] = [d['id'] for d in references]
    evidence['additional_city_ids'] = [d['id'] for d in additional]
    evidence['verified_diagnostic_count'] = len(diagnostics)
    city_tails = [d['split_half']['500'] for d in references]
    city_summary = {key: sum(d[key] for d in city_tails) for key in (
        'total_regions', 'finite_regions', 'missing_regions', 'negative_regions',
        'below_half_regions', 'no_local_capture_regions')}
    # Reproduce the accepted descriptive totals from the retained tables already
    # read above. These are overlapping city-by-region instances, not new regions.
    assert tuple(city_summary.values()) == (27500, 27449, 51, 186, 2062, 2266)
    source_coverage = [d['families']['source_removal']['available_fraction']['mean'] for d in references]
    assert all(d['families']['bootstrap']['available_fraction']['min'] == 1 for d in references)
    assert (f'{100*min(source_coverage):.4f}', f'{100*max(source_coverage):.4f}') == ('98.6547', '99.9739')
    evidence['city_reference_summary'] = {**city_summary, 'cut': 500, 'city_settings': len(references),
        'unit': 'City-by-region instances; overlapping city windows are not unique national regions.',
        'bootstrap_available_fraction': 1,
        'mean_source_omission_available_fraction_range': [min(source_coverage), max(source_coverage)]}
    city_options = ''.join('<option value="'+html.escape(d['scope'], quote=True)+'"'
                           +(' selected' if d['scope'] == 'city-zurich' else '')+'>'
                           +html.escape(d['name'])+'</option>' for d in references)
    zurich_tail = diagnostic['split_half']['500']
    assert (zurich_tail['finite_regions'], zurich_tail['negative_regions'], zurich_tail['below_half_regions']) == (499, 5, 29)
    assert len(zurich_tail['missing_details']) == 1
    missing = zurich_tail['missing_details'][0]
    assert (missing['cells'], missing['captures'], missing['half_available_cells']) == (37, 0, [0, 37])
    replacements = {
        '{{ARI_MIN}}': f'{min(ari):.3f}', '{{ARI_MEDIAN}}': f'{statistics.median(ari):.3f}',
        '{{ARI_MAX}}': f'{max(ari):.3f}',
        '{{COMMON_SUPPORT}}': f'{100*resolution["minimum_common_support_fraction"]:.2f}',
        '{{FINE_DISAGREEMENT}}': f'{100*resolution["median_fine_to_best_coarse_disagreement"]:.2f}',
        '{{COARSE_DISAGREEMENT}}': f'{100*resolution["median_coarse_to_best_fine_disagreement"]:.2f}',
        '{{ZURICH_LINK}}': html.escape(zurich_link, quote=True),
        '{{ADAPTIVE_SUMMARY}}': _summary_table(national_groups['adaptive'], 'Capture-count maps: national block resampling at 20 regions'),
        '{{GAUSSIAN_SUMMARY}}': _summary_table(national_groups['gaussian'], 'Fixed-distance maps: national block resampling at 20 regions'),
        '{{ADAPTIVE_TABLES}}': ''.join(_setting_details(d) for d in national_groups['adaptive']),
        '{{GAUSSIAN_TABLES}}': ''.join(_setting_details(d) for d in national_groups['gaussian']),
        '{{CITY_OPTIONS}}': city_options,
        '{{CITY_REFERENCE_TABLES}}': ''.join(_setting_details(d) for d in references),
        '{{CITY_ADDITIONAL_TABLES}}': ''.join(_setting_details(d) for d in additional),
        '{{CITY_REFERENCE_COUNT}}': str(len(references)), '{{CITY_ADDITIONAL_COUNT}}': str(len(additional)),
        '{{CITY_COUNT}}': str(len(cities)), '{{DIAGNOSTIC_COUNT}}': str(len(diagnostics)),
        '{{NATIONAL_COUNT}}': str(national_count),
        '{{ADAPTIVE_COUNT}}': str(len(national_groups['adaptive'])), '{{GAUSSIAN_COUNT}}': str(len(national_groups['gaussian'])),
        '{{CITY_INSTANCE_COUNT}}': f'{city_summary["total_regions"]:,}',
        '{{CITY_FINITE_COUNT}}': f'{city_summary["finite_regions"]:,}',
        '{{CITY_MISSING_COUNT}}': str(city_summary['missing_regions']),
        '{{CITY_NEGATIVE_COUNT}}': str(city_summary['negative_regions']),
        '{{CITY_WEAK_COUNT}}': f'{city_summary["below_half_regions"]:,}',
        '{{CITY_NO_CAPTURE_COUNT}}': f'{city_summary["no_local_capture_regions"]:,}',
        '{{SOURCE_AVAIL_MIN}}': f'{100*min(source_coverage):.4f}', '{{SOURCE_AVAIL_MAX}}': f'{100*max(source_coverage):.4f}',
        '{{PENDING_COUNT}}': str(diagnostic_handoff['pending_available_primary_count']),
        '{{PENDING_SENTENCE}}': (f"All {len(diagnostics)} saved primary settings now have verified diagnostics." if not diagnostic_handoff['pending_available_primary_count'] else
                                 f"The {len(diagnostics)} settings listed here have verified diagnostics; {diagnostic_handoff['pending_available_primary_count']} other primary settings still await completed, verified diagnostic results in this release."),
        '{{MISSING_RETENTION}}': f'{100*missing["bootstrap_retention"]:.1f}',
    }
    out = stage/'atlas/region-evidence'
    out.mkdir(parents=True, exist_ok=True)
    _figures(out, resolution, diagnostic)
    page = PAGE
    for key, value in replacements.items():
        page = page.replace(key, value)
    assert '{{' not in page
    (out/'index.html').write_text(page)
    (out/'evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False))
    return {'url': '/atlas/region-evidence/', 'model': index['model'],
            'resolution_comparisons': len(comparisons), 'verified_diagnostic_ids': list(diagnostics),
            'city_reference_count': len(references), 'additional_city_count': len(additional),
            'source_sha256': sources, 'files': {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(out.iterdir()) if path.is_file()}}


PAGE = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How sensitive are the regions? · Swiss Landscape Signatures</title>
<style>
@font-face{font-family:Areal;src:url(/assets/fonts/Areal.woff2) format('woff2');font-display:swap}
:root{color-scheme:dark;font-family:Areal,Arial,sans-serif;background:#000;color:#eee}*{box-sizing:border-box}body{margin:0}a{color:inherit;text-underline-offset:4px}a:focus-visible,summary:focus-visible{outline:2px solid white;outline-offset:5px}nav{padding:22px 5vw;display:flex;gap:25px;border-bottom:1px solid #333;flex-wrap:wrap;font-size:14px}main{max-width:1100px;padding:60px 5vw 80px;margin:auto}h1{font-size:clamp(36px,5vw,62px);line-height:1.08;font-weight:500;letter-spacing:-.035em;max-width:850px;margin:0 0 26px}h2{font-size:30px;font-weight:500;letter-spacing:-.025em}h3{font-size:21px;font-weight:500}.lead{font-size:22px;line-height:1.5;max-width:850px}p,li,dd{line-height:1.65}section{border-top:1px solid #333;padding-top:30px;margin-top:45px}figure{margin:30px 0}figure img{width:100%;height:auto;display:block}figcaption,.fine{font-size:14px;color:#bdbdc3;line-height:1.6}details{border-top:1px solid #333;padding:18px 0;margin-top:20px}summary{cursor:pointer;font-size:16px}dl{display:grid;grid-template-columns:minmax(170px,1fr) 3fr;gap:12px 25px}dt{font-weight:600;line-height:1.6}dd{margin:0}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:12px 10px;border-bottom:1px solid #333;text-align:right}th:first-child{text-align:left}thead th{font-weight:500;vertical-align:bottom}.button{display:inline-block;border:1px solid #777;padding:13px 17px;text-decoration:none;margin:12px 0}.finding{border-left:2px solid #74cbd6;padding-left:22px}footer{margin-top:40px;padding-top:22px;border-top:1px solid #333;font-size:13px}@media(max-width:650px){main{padding-top:38px}dl{display:block}dt{margin-top:20px}h2{font-size:26px}.lead{font-size:19px}nav{gap:16px}}
[hidden]{display:none!important}#city-evidence-select{display:block;margin:9px 0 24px;padding:12px 14px;font:inherit;background:#111;color:#eee;border:1px solid #666;width:min(420px,100%)}label[for=city-evidence-select]{font-size:15px}select:focus-visible{outline:2px solid white;outline-offset:4px}
</style></head><body>
<nav aria-label="Site"><a href="/">Swiss Landscape Signatures</a><a href="/#/atlas">Atlas</a><a href="/#/cities">Cities</a><a href="/discoveries/">Discoveries</a></nav>
<main><h1>How sensitive are the regions?</h1>
<p class="lead">Changing the analysis grid materially changes which places fall in the same region. Finer dots or a finer grid do not by themselves establish more accurate landscape boundaries.</p>
<p>The maps organise similarities in photographed environments. These checks ask how much that organisation changes when the calculation changes. They are separate from testing whether people perceive the same landscape differences.</p>
<p class="fine">Verified diagnostics cover all {{NATIONAL_COUNT}} national settings, a common reference for {{CITY_REFERENCE_COUNT}} cities and {{CITY_ADDITIONAL_COUNT}} additional city settings. <a href="#national-checks">National results</a> · <a href="#city-checks">Choose a city</a> · <a href="#zurich">A limit of high agreement</a></p>

<section id="resolution"><h2>Grid spacing makes a difference</h2>
<p>We compared independently fitted national regionalizations on <strong>500 m and 1 km analysis grids</strong>, holding the neighbourhood scale and number of regions constant. Ten neighbourhood scales and six region counts produce 60 comparisons. These comparison maps do not replace the primary maps.</p>
<figure><img src="grid-agreement.svg" alt="Adjusted Rand agreement between independently fitted 500 metre and 1 kilometre national grids, for ten neighbourhood scales and six region counts. Values range from 0.395 to 0.793."><figcaption>Each square compares two complete regionalizations at the same settings. Higher values mean more similar grouping; 1 means identical group membership. This is the adjusted Rand index, not the percentage of places that kept their region.</figcaption></figure>
<p class="finding">Agreement ranges from <strong>{{ARI_MIN}} to {{ARI_MAX}}</strong>, with a median of <strong>{{ARI_MEDIAN}}</strong>. At least <strong>{{COMMON_SUPPORT}}%</strong> of each map’s supported area overlaps its counterpart, so changes in coverage alone do not explain the membership differences.</p>
<details><summary>What the comparison measures</summary>
<p>The adjusted Rand index compares whether pairs of locations are grouped together in both maps, correcting for chance agreement. It is symmetric; 0 indicates chance-level agreement and negative values are possible. The figure uses the same 0–1 colour range throughout.</p>
<p>A second measure matches each region to the region in the other map sharing the most locations. Median disagreement is {{FINE_DISAGREEMENT}}% going from the finer map to the coarser map, and {{COARSE_DISAGREEMENT}}% in reverse. These are two directional, potentially many-to-one matches, not one-to-one region correspondences.</p>
<p>Comparison uses common supported locations, assigning each finer location to its enclosing coarser location. Reported areas refer to the rectangular analytical extent, which includes supported locations outside Switzerland; they are not percentages of Swiss land. Both grids use all 2,112 original model coordinates. Their hierarchies are independently fitted, not resized versions of a coloured map.</p>
<p>Numerical checks replay the saved trees and cuts and check the complete support masks. They do not independently optimise every merge or establish physical boundary accuracy. Choosing the finer grid therefore remains a modelling choice.</p></details></section>

<section id="national-checks"><h2>National agreement depends on available evidence</h2>
<p>All <strong>{{ADAPTIVE_COUNT}} capture-count settings and {{GAUSSIAN_COUNT}} fixed-distance settings</strong> have verified diagnostic results at <strong>5, 10, 20, 50 and 100 regions only</strong>. Each exact table states its verified variant count. The two methods are reported separately; each result belongs to its exact setting.</p>
<p>The national block test resamples <strong>5 km geographic blocks with replacement</strong>, so some blocks contribute repeatedly and others not at all. Missing estimates count as zero retained membership. Availability must therefore be read alongside agreement:</p>
<p class="finding">The settings use different primary areas as well as different neighbourhoods. This is <strong>not a controlled ranking of which setting is better</strong>. Low retention combines unavailable estimates with changes in grouping; high retention does not prove accurate boundaries or well-supported content.</p>
<details><summary>How to interpret the tests and tables</summary><p>The 20 national block-resampling variants draw with replacement from 5 km blocks. The city tests instead use positive exponential reweighting of 500 m blocks: all blocks keep positive weight. These are different tests, not directly comparable national and city reliability scores.</p><p>Source removal, equal source weighting and coordinate rescaling use maximum-overlap membership retention: each primary region is paired with the test region sharing the most locations, and retained membership is counted over all primary locations. Multiple primary regions can match the same test region. This is neither boundary stability, Jaccard similarity nor the adjusted Rand index above.</p><p>Missing estimates are temporarily filled from the primary field to preserve the fitting graph. They earn no agreement credit, but can still influence neighbouring partitions. Available-estimate percentages refer to each setting’s own primary analysis locations; the study extent is not a Swiss land-area denominator.</p><p>In exact-results tables, percentage pairs mean <strong>available estimates / retained membership</strong>, averaged across the variants in each family. Profile correlation is the median over finite raw-coordinate split-half regional profiles. The finite count and counts below 0 and 0.5 describe the tail hidden by that median; these are descriptive reference values, not acceptance thresholds. Each half uses its own available locations within fixed primary regions.</p><p>Only the listed region counts have measured diagnostics. The maps retain all saved intermediate cuts, without interpolating diagnostic scores for them.</p></details>
<h3 id="national-adaptive">Capture-count neighbourhoods</h3><p>The neighbourhood expands until the requested capture support is reached.</p>
{{ADAPTIVE_SUMMARY}}
{{ADAPTIVE_TABLES}}
<h3 id="national-gaussian">Fixed-distance neighbourhoods</h3><p>Nearby captures receive Gaussian distance weights at the selected kilometre scale. The saved support is <strong>approximate peak-normalized effective capture mass</strong>, not an ordinary capture count or exact finite-kernel unit-peak normalization. This inherited approximation is retained in the fields, availability masks and diagnostics.</p>
{{GAUSSIAN_SUMMARY}}
{{GAUSSIAN_TABLES}}
</section>

<section id="city-checks"><h2>Choose a city to inspect its evidence</h2><p>All <strong>{{CITY_REFERENCE_COUNT}} city study areas</strong> have a verified reference setting at <strong>30 captures per estimate</strong>. There are also {{CITY_ADDITIONAL_COUNT}} verified settings at other capture counts. Results cover <strong>5, 10, 20, 50, 100, 200 and 500 regions</strong>; each table states the retained variant count. The separate 5 km Zürich regrouping is not covered by these results.</p>
<p>These are evidence records for each setting, not a ranking of cities. City block tests keep all 500 m blocks at positive weight. Full bootstrap availability therefore does not mean that two independent subsets support every fine region. Exact tables retain finite-profile counts and correlation tails alongside average agreement.</p>
<details><summary>What appears across the city reference results?</summary><p>At 500 regions per city there are <strong>{{CITY_INSTANCE_COUNT}} city-by-region instances</strong>. Their study windows sometimes overlap, so these are not unique national regions. Split-half profile correlations are finite for {{CITY_FINITE_COUNT}} instances and missing for {{CITY_MISSING_COUNT}}; {{CITY_NEGATIVE_COUNT}} are negative and {{CITY_WEAK_COUNT}} are below 0.5, including the negatives. The reference values describe the distribution, not acceptance thresholds.</p><p><strong>{{CITY_NO_CAPTURE_COUNT}} instances have no captures inside their region.</strong> Their estimates rely on neighbouring observations. This does not automatically make them invalid, but local support must be distinguished from repeated membership. The exact tables report this count at every tested cut.</p><p>All city bootstrap variants retain 100% estimate availability under positive exponential weights. Mean availability across source omissions ranges from {{SOURCE_AVAIL_MIN}}% to {{SOURCE_AVAIL_MAX}}% across cities. Available estimates, source sensitivity and missing or weak split-half profiles therefore remain visible together.</p></details>
<label for="city-evidence-select">City</label><select id="city-evidence-select">{{CITY_OPTIONS}}</select>
<h3>Reference: 30 captures per estimate</h3>
<div id="city-reference-checks">{{CITY_REFERENCE_TABLES}}</div>
<div id="city-additional-checks"><h3>Additional verified settings for this city</h3>{{CITY_ADDITIONAL_TABLES}}</div>
<p id="city-no-additional" class="fine" hidden>No other capture-count settings for this city have verified diagnostic results in this snapshot.</p>
</section>

<section id="zurich"><h2>The Zürich checks reveal a limit of high agreement</h2>
<p>This example uses the <strong>15 km Zürich study area, with 30 captures per local estimate</strong>. Its figure and the finer-region example below belong to that exact setting. <a href="#checks-city-zurich-adaptive_00030">Open its complete results table</a>.</p>
<a class="button" href="{{ZURICH_LINK}}" target="_top">Explore the tested Zürich map →</a>
<figure><img src="zurich-checks.svg" alt="Membership retention in Zürich across seven tested region counts under geographic-block reweighting, source removal, equal-source weighting and coordinate standardisation."><figcaption>Lines show mean membership retention across each test family. Shading spans the least and most agreement among its variants; it is not a confidence interval. The dots mark the seven measured cuts. Connecting lines are visual guides, not results for intermediate region counts.</figcaption></figure>
<p class="finding">At 20 regions, geographic-block reweighting retains <strong>84.9%</strong> of membership on average. Removing one source averages <strong>89.1%</strong>, but individual removals range from <strong>58.9% to 95.8%</strong>. Equal source weighting retains <strong>76.3%</strong>. Source composition therefore makes a material difference even where some checks agree closely.</p>
<dl>
<dt>Reweight geographic blocks</dt><dd>Twenty positive exponential reweightings of 500 m blocks test sensitivity to which photographed areas contribute most; every block keeps positive weight.</dd>
<dt>Remove one image source</dt><dd>Eight variants each omit one source, asking whether the grouping depends heavily on that collection.</dd>
<dt>Give sources equal weight</dt><dd>One variant equalises the total contribution of the eight available sources.</dd>
<dt>Rescale model coordinates</dt><dd>One variant gives each coordinate unit variation in the primary field, testing how the relative weighting of visual differences affects the grouping.</dd>
</dl>
<details><summary>Exact results and their limits</summary>
<p>For each primary region, choose the test region sharing the most locations, then count how many primary locations remain in that match. The reported percentage weights all primary locations equally. Different primary regions can match the same test region. This is <strong>maximum-overlap membership retention</strong>, not a boundary-stability measure, Jaccard similarity, or the adjusted Rand index above.</p>
<p>Profile correlation is the median correlation of raw 2,112-coordinate region profiles from two geographic-block halves, measured inside fixed primary regions. Each half uses its own available locations. At 500 regions, <strong>499 of 500</strong> have finite correlations: <strong>5 are negative and 29 are below 0.5</strong>. These describe the distribution, not an acceptance threshold. The high median alone hides this tail.</p>
<p>The remaining region has <strong>37 analysis locations but no captures inside it</strong>. Its neighbourhood-based estimates draw on photographs elsewhere. One split half provides no estimates there and the other provides 37, so their profile correlation is undefined. Despite this, its bootstrap membership retention is <strong>{{MISSING_RETENTION}}%</strong>. High retention alone is not evidence that both halves support the region’s visual content.</p>
<p>If a weighted variant lacks an estimate at a location, the primary value fills that location to keep the fitting graph connected. It receives zero agreement credit, but its filled value can still influence neighbouring partitions. This limits how independently the variants test the original partition.</p>
<p>The independent verification checks weights, availability, retained trees, cuts and agreement, with direct field reconstruction at representative locations. It does not independently refit every merge or reconstruct every regional split-half mean. Verification confirms numerical provenance and diagnostic consistency, not landscape meaning or human relevance.</p>
</details></section>

<section><h2>What is available in the Atlas</h2><p>The sliders expose saved, verified primary regionalizations. {{PENDING_SENTENCE}} A completed map is not a declaration that its boundaries are stable. Missing city settings remain unavailable, and available settings need not form a continuous sequence. The region-count slider includes intermediate cuts that have not received separate robustness tests.</p><p>National profiles use a 500 m analysis grid and city profiles use a 50 m grid. Neighbourhood averaging sets their effective information scale. The photograph-location dots improve display legibility; they do not add independent fine-scale measurements.</p></section>
<footer><a href="evidence.json">Download the measured results and source hashes</a> · <a href="/#/atlas">Return to the Atlas</a></footer>
</main><script>
const cityChoice=document.getElementById('city-evidence-select');
function selectEvidenceCity(scope){
  cityChoice.value=scope;
  document.querySelectorAll('[data-city-scope]').forEach(node=>{node.hidden=node.dataset.cityScope!==scope;});
  const hasAdditional=[...document.querySelectorAll('#city-additional-checks [data-city-scope]')].some(node=>node.dataset.cityScope===scope);
  document.getElementById('city-additional-checks').hidden=!hasAdditional;
  document.getElementById('city-no-additional').hidden=hasAdditional;
}
function showLinkedCheck(){
  const node=document.getElementById(location.hash.slice(1));
  if(node?.tagName==='DETAILS'){
    if(node.dataset.cityScope)selectEvidenceCity(node.dataset.cityScope);
    node.open=true;
  }
}
cityChoice.addEventListener('change',()=>{
  selectEvidenceCity(cityChoice.value);
  const anchor='checks-'+cityChoice.value+'-adaptive_00030';
  document.getElementById(anchor).open=true;
  location.hash=anchor;
});
selectEvidenceCity(cityChoice.value);
addEventListener('hashchange',showLinkedCheck);
showLinkedCheck();
</script></body></html>'''
