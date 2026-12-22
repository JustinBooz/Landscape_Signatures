#!/usr/bin/env python3
"""Deterministic local research report; never modifies the frozen experiment runner.

Requires baseline_complete.json. All 12 panel cases, including failed originals,
are retained. Perturbations receive no added threshold or semantic admission.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/local_perturbation'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def esc(value):
    return html.escape(str(value), quote=True)


def num(value):
    return format(float(value), '.9g') if value is not None else '—'


def percent(value):
    return format(float(value)*100, '.5g')+'%'


def plot(rows, domain):
    """Signed, common-within-photo scale; raw values printed alongside every bar."""
    lo, hi = domain
    if hi-lo < 1e-12:
        lo, hi = -.01, .01
    pad = (hi-lo)*.09; lo -= pad; hi += pad
    xleft, xright = 115, 535
    xx = lambda v: xleft+(v-lo)/(hi-lo)*(xright-xleft)
    zero = xx(0)
    out = ['<svg role="img" aria-label="Signed peak coefficient drops for peak and three control interventions" viewBox="0 0 780 188">']
    for v in (lo, 0, hi):
        if v == 0 or v in (lo, hi):
            out.append(f'<line x1="{xx(v):.4f}" x2="{xx(v):.4f}" y1="13" y2="145" stroke="#ddd"/>')
    for i, row in enumerate(rows):
        y = 20+i*32; val = float(row['peak_coefficient_drop']); at = xx(val)
        color = '#235866' if row['location'] == 'peak' else '#929a9d'
        label = 'Peak area' if row['location'] == 'peak' else 'Control '+str(int(row['location'][-1])+1)
        out.append(f'<text x="3" y="{y+15}" font-size="15">{label}</text>')
        out.append(f'<rect x="{min(zero,at):.4f}" y="{y}" width="{max(abs(at-zero),.6):.4f}" height="21" fill="{color}"/>')
        out.append(f'<text x="565" y="{y+15}" font-size="15" font-family="monospace">{num(val)}</text>')
    out += [f'<line x1="{zero:.4f}" x2="{zero:.4f}" y1="13" y2="145" stroke="#344"/>',
            f'<text x="{zero:.4f}" y="164" text-anchor="middle" font-size="12">0</text>',
            '<text x="115" y="184" font-size="12">← coefficient increased</text>',
            '<text x="535" y="184" text-anchor="end" font-size="12">coefficient decreased →</text>', '</svg>']
    return ''.join(out)


def render(root):
    required = [root/'protocol.json', root/'baselines.json', root/'baseline_complete.json']
    for p in required:
        if not p.exists():
            raise SystemExit(f'Not ready: required completed baseline input missing: {p}')
    protocol, raw, summary = [json.loads(p.read_text()) for p in required]
    protocol_sha = digest(required[0])
    assert raw['protocol_sha256'] == protocol_sha, 'Baseline protocol identity mismatch'
    examples = protocol['examples']
    assert len(examples) == 12 and len(raw['examples']) == 12, 'Retain the complete fixed panel'
    baselines = {r['image_uid']: r for r in raw['examples']}
    assert set(baselines) == {r['image_uid'] for r in examples}
    failed = sorted(u for u,r in baselines.items() if not r['numerical_guard_pass'])
    assert sorted(summary['failed']) == failed and summary['passed'] == 12-len(failed)
    inputs = required[:]; result_by_uid = {}
    note_path=root/'diagnostic_note.json'
    diagnostic_note=json.loads(note_path.read_text()) if note_path.exists() else None
    if diagnostic_note is not None:
        inputs.append(note_path)
    for x in examples:
        p = root/(x['image_uid']+'.effects.json')
        if p.exists():
            z = json.loads(p.read_text())
            assert z['protocol_sha256'] == protocol_sha, 'Effect protocol identity mismatch'
            assert baselines[x['image_uid']]['numerical_guard_pass'], 'Effects exist for unreproduced original'
            assert len(z['effects']) == 8
            assert {(r['mode'],r['location']) for r in z['effects']} == {
                (m,l) for m in ('blur','mean') for l in ('peak','control0','control1','control2')}
            assert all(r['image_uid']==x['image_uid'] and r['atom']==x['atom'] for r in z['effects'])
            result_by_uid[x['image_uid']] = z; inputs.append(p)
    complete = root/'complete.json'
    if complete.exists():
        c = json.loads(complete.read_text())
        assert c['protocol_sha256'] == protocol_sha and c['interventions'] == 8*len(result_by_uid)
        inputs.append(complete)
    state = 'Complete intervention results' if complete.exists() else 'Baseline complete; intervention results available for '+str(len(result_by_uid))+' photographs'
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Regional atom intervention check · 12 photographs</title><style>',
        'body{margin:0;background:#f3f1eb;color:#25322f;font:16px/1.55 system-ui,sans-serif}main{max-width:1280px;margin:48px auto;padding:0 24px}h1{font-size:clamp(30px,4vw,48px);line-height:1.1}h2{font-size:25px;margin:0 0 8px}h3{font-size:20px}a{color:#235866}article{background:#fff;border:1px solid #d4d8d1;border-radius:9px;margin:32px 0;padding:24px}.lead{max-width:950px;font-size:18px}.note{background:#e9eee9;border-left:4px solid #698278;padding:14px 18px}.caution{background:#f4e9d5;border-left:4px solid #a07835;padding:14px 18px}.meta,.small{font-size:13px;color:#52605b}.grid{display:grid;grid-template-columns:minmax(240px,420px) minmax(350px,1fr);gap:24px}.photo{max-width:100%;display:block;border-radius:3px}figure{margin:0}figcaption{font-size:13px;margin-top:8px}.operations{display:grid;grid-template-columns:1fr 1fr;gap:22px}.op{min-width:0}svg{width:100%;height:auto;overflow:visible}table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}th,td{border-bottom:1px solid #ddd;text-align:left;padding:7px 5px;vertical-align:top}th{font-weight:600}td.numeric{font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}.mini{display:grid;grid-template-columns:1fr 1fr;gap:10px}.mini figure{margin:10px 0}.mini img{width:100%}.status{font-size:13px;border:1px solid #9bacaa;border-radius:4px;padding:3px 7px;white-space:nowrap}.anchors{display:flex;flex-wrap:wrap;gap:8px 18px}summary{cursor:pointer;color:#235866}code{overflow-wrap:anywhere;font-size:12px}footer{border-top:1px solid #ccd0c9;padding:24px 0;font-size:13px}@media(max-width:850px){.grid,.operations{grid-template-columns:1fr}article{padding:16px}main{padding:0 12px}}',
        '</style></head><body><main><p class="meta">Local research artifact · fixed 12-photo panel · seed 20260923</p><h1>Does the regional response depend on that part of the photograph?</h1>',
        f'<p class="lead"><b>{summary["passed"]} of 12 originals reproduced within the frozen numerical tolerance.</b> {esc(state)}. These photographs were deliberately selected before this experiment: three examples for each of four atoms. They do not represent the dictionary or the national corpus.</p>',
        '<p class="note">The experiment changes pixels in a fixed region and measures the response. It can establish local dependence or context propagation. It does not identify an object boundary, certify landscape meaning, or create a semantic exclusion mask. No pass threshold is applied to intervention effects.</p>',
        '<p>Positive drop means the coefficient decreased; negative drop means it increased. For each operation, the peak area is compared with all three fixed equal-area controls. Controls match boundary class and are at least two grid cells away. Both operations use the same control positions.</p>',
        '<p class="small">Blur uses Gaussian radius 16; mean replacement fills the area with its original mean RGB. Equal area does not mean equal information content. Changes beyond direct support exclude nearby regions touched through bicubic resizing, native patch overlap and fractional pooling. Effects comparable to original reproduction discrepancies remain unresolved.</p>',
        '<p><a href="protocol.json">Frozen protocol</a> · <a href="baselines.json">All baseline measurements</a> · <a href="baseline_complete.json">Baseline completion / memory</a>' + (' · <a href="complete.json">Intervention completion</a>' if complete.exists() else '')+'</p>',
        f'<p class="small">Baseline measured GPU peak: {num(summary["gpu_peak_allocated_gib"])} GiB allocated; {num(summary["gpu_peak_reserved_gib"])} GiB reserved. Runtime {num(summary["elapsed_seconds"])} seconds. These are numerical feasibility measurements.</p>',
        '<nav class="anchors">'+''.join(f'<a href="#{x["image_uid"]}">{x["atom"]} · {i+1:02}</a>' for i,x in enumerate(examples))+'</nav>']
    if diagnostic_note is not None:
        parts += ['<section class="caution"><h2>'+esc(diagnostic_note['title'])+'</h2>']
        parts += ['<p>'+esc(p)+'</p>' for p in diagnostic_note['paragraphs']]
        parts += ['<p>'+' · '.join('<a href="'+esc(x['href'])+'">'+esc(x['label'])+'</a>' for x in diagnostic_note['links'])+'</p></section>']
    for i,x in enumerate(examples):
        u = x['image_uid']; b = baselines[u]; peak = x['argmax']; p0 = float(b['reproduced_grid'][peak])
        original = root/(u+'.png'); assert original.exists(); inputs.append(original)
        status = 'Original reproduced within tolerance' if b['numerical_guard_pass'] else 'Original reproduction failed'
        ulps = protocol['baseline_guard']['target_coefficient_fp16_ulps']*float(np.spacing(np.float16(x['max'])))
        token_floor = protocol['baseline_guard']['stored_token_min_cosine']
        rel_ceiling = protocol['baseline_guard']['stored_token_max_relative_l2']
        score_limit = protocol['baseline_guard']['target_coefficient_max_error_fraction_of_peak']*x['max']+ulps
        sae_limit = protocol['baseline_guard']['sae_reference_max_error_fraction_of_peak']*x['max']+ulps
        parts += [f'<article id="{u}"><p class="meta">Photograph {i+1:02} / 12 · {esc(x["source"])} · stored image precision {esc(x["precision"].upper())}</p>',
            f'<h2>Region atom {x["atom"]} <span class="status">{status}</span></h2><p class="small"><code>{u}</code> · native row {x["native_row"]} · original peak cell {peak} (row {peak//8}, column {peak%8}; zero-based)</p><div class="grid"><figure>',
            f'<a href="{u}.png"><img class="photo" loading="lazy" src="{u}.png" alt="Original canonical crop for photograph {i+1}, atom {x["atom"]}"></a><figcaption>Original centered 518 × 518 crop, before intervention. No semantic mask is overlaid. Image shown for content review.</figcaption></figure><div>',
            f'<p>Stored peak: <b>{num(x["max"])}</b>. Reproduced coefficient at the original peak: <b>{num(p0)}</b>.</p>',
            '<table><thead><tr><th>Baseline check</th><th>Measured</th><th>Frozen limit</th></tr></thead><tbody>',
            f'<tr><td>Minimum regional token cosine</td><td>{num(b["token_min_cosine"])}</td><td>≥ {num(token_floor)}</td></tr>',
            f'<tr><td>Maximum relative token L2 error</td><td>{num(b["token_max_relative_l2"])}</td><td>≤ {num(rel_ceiling)}</td></tr>',
            f'<tr><td>Stored tokens → SAE: maximum coefficient error</td><td>{num(b["sae_stored_reference_max_error"])}</td><td>≤ {num(sae_limit)}</td></tr>',
            f'<tr><td>Original image → SAE: maximum coefficient error</td><td>{num(b["original_target_max_error"])}</td><td>≤ {num(score_limit)}</td></tr>',
            f'<tr><td>Tokens bitwise identical</td><td colspan="2">{esc(b["token_bitwise_identical"])}</td></tr></tbody></table>',
            '<p class="small">Token checks cover every one of the 64 regions. Coefficient errors cover this selected atom across all 64 regions. The score limits include the frozen allowance for fp16 rounding. Passing is tolerance-based, not necessarily bitwise identity.</p></div></div>']
        if not b['numerical_guard_pass']:
            parts += ['<p class="caution">This original did not meet the frozen reproduction check. No intervention result is interpreted for this photograph. Failure remains part of the panel; it is not evidence that the photograph lacks landscape content.</p></article>']
            continue
        z = result_by_uid.get(u)
        if z is None:
            parts += ['<p class="note">Original reproduction is complete. Intervention measurements are not yet available in this rendered snapshot.</p></article>']
            continue
        data = z['effects']; vals = [float(r['peak_coefficient_drop']) for r in data]
        domain = (min([0]+vals),max([0]+vals)); contrasts = {r['mode']:r for r in z['contrasts']}
        parts += [f'<p><a href="{u}.effects.json">Raw 64-region responses, token changes, controls and contrasts</a></p><div class="operations">']
        for mode,title in [('blur','Blur within the area'),('mean','Mean RGB replacement')]:
            rows = sorted([r for r in data if r['mode']==mode], key=lambda r: ['peak','control0','control1','control2'].index(r['location']))
            con = contrasts[mode]; calc = rows[0]['peak_coefficient_drop']-float(np.mean([r['peak_coefficient_drop'] for r in rows[1:]]))
            assert math.isclose(calc,con['peak_minus_mean_control_drop'],abs_tol=1e-10)
            parts += [f'<section class="op"><h3>{title}</h3><p class="small">Change at the original peak coefficient. The two plots use the same numeric scale.</p>', plot(rows,domain),
                f'<p>Peak drop minus mean control drop: <b>{num(calc)}</b>' +
                (f' ({percent(calc/p0)} of the reproduced original coefficient)' if p0 else '')+'.</p>',
                '<div class="scroll"><table><thead><tr><th>Area altered</th><th>Peak drop</th><th>Frame max drop</th><th>Total absolute change</th><th>Outside direct support</th><th>Outside share</th></tr></thead><tbody>']
            for row in rows:
                label = 'Peak' if row['location']=='peak' else 'Control '+str(int(row['location'][-1])+1)
                parts.append('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in [label,num(row['peak_coefficient_drop']),num(row['frame_max_drop']),num(row['total_absolute_change']),num(row['outside_direct_support_absolute_change']),percent(row['outside_direct_support_share'])])+'</tr>')
            parts += ['</tbody></table></div><p class="small">Absolute changes sum over this atom’s 64 coefficients. Outside share is a fraction of total absolute change, not a fraction of landscape content; inspect its absolute value when the denominator is small.</p>',
                '<details><summary>Inspect the four interventions and exact boxes</summary><div class="mini">']
            for row in rows:
                name = u+'.'+mode+'.'+row['location']+'.png'; img = root/name
                assert img.exists(), f'Missing declared intervention image: {img}'; inputs.append(img)
                label = 'Peak area' if row['location']=='peak' else 'Control '+str(int(row['location'][-1])+1)
                parts.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="{esc(label)} altered with {mode}"></a><figcaption>{label}; box {esc(row["box"])}. Directly touched pooled regions: {esc(row["directly_touched_regions"])}.</figcaption></figure>')
            parts += ['</div></details></section>']
        parts += ['</div></article>']
    parts += ['<footer><p>Original pixels come from the existing caption cache, with exact UID/member and production tar-route checks. Cached JPEG bytes were not independently re-read from tar for this experiment. Reproduction of stored region tokens and coefficients is reported above.</p>',
        '<p>Geographic structure and review of visible photographic content are separate evidence. Strong local dependence can belong to landscape, equipment, weather, or another visual feature. Weak dependence can reflect redundancy or context; it does not reject landscape signal.</p>',
        f'<p>Frozen protocol SHA256: <code>{protocol_sha}</code>. <a href="render_receipt.json">Deterministic rendering inputs</a>.</p></footer></main></body></html>']
    page = ''.join(parts)
    dest = root/'index.html'; tmp = dest.with_suffix('.tmp.html'); tmp.write_text(page); tmp.replace(dest)
    receipt = dict(renderer_sha256=digest(__file__), protocol_sha256=protocol_sha,
        n_originals=12,n_baseline_pass=summary['passed'],n_effect_cases=len(result_by_uid),
        input_sha256={str(p.relative_to(root)):digest(p) for p in sorted(set(inputs))},
        output_sha256=digest(dest))
    tmp = root/'render_receipt.tmp.json'; tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n'); tmp.replace(root/'render_receipt.json')
    print(json.dumps(dict(output=str(dest), originals=12, baseline_pass=summary['passed'], effect_cases=len(result_by_uid))))


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    args=ap.parse_args(); render(args.root)


if __name__=='__main__':
    main()
