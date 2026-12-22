#!/usr/bin/env python
"""Deterministic HTML consumer of frozen evidence; performs no analysis or fitting."""
from __future__ import annotations
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
from html.parser import HTMLParser

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/caption_evidence'
CORRECTED = ROOT / 'creator_balanced_corrected'
ATOMS = [1314, 2615, 2985, 3077, 2148, 3496, 13760, 31096]
FAMILIES = ['gemma4', 'molmo2']


def identity(path):
    p = Path(path)
    data = p.read_bytes()
    return {'path': str(p), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def esc(value):
    return html.escape(str(value), quote=True)


def url(path):
    return quote(os.path.relpath(Path(path), ROOT), safe='/')


def link(path, label):
    return f'<a href="{url(path)}">{esc(label)}</a>'


def terms(items, metric):
    if not items:
        return '<p class="muted">No defined effect with this sign.</p>'
    lines = []
    for item in items:
        n, c = item['term_images'], item['term_creators']
        support = f'{n:,} photographs · {c:,} creators'
        limited = ' <span class="badge warning">≤2 creators</span>' if c <= 2 else ''
        number = f"{100*item[metric]:+.1f} pp" if metric == 'on_off_difference' else f"r {item[metric]:+.3f}"
        lines.append(f'<li><span class="term">{esc(item["term"])}</span> <b>{number}</b>{limited}<small>{support}</small></li>')
    return '<ul class="terms">' + ''.join(lines) + '</ul>'


def contrast_cell(item, key, metric):
    ranked = item[key]
    preview = terms(ranked['positive'][:3], metric)
    more = '<details><summary>All displayed positive and negative terms</summary>'
    more += '<h4>Positive</h4>' + terms(ranked['positive'], metric)
    more += '<h4>Negative</h4>' + terms(ranked['negative'], metric) + '</details>'
    return preview + more


class CaptionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.active = None
        self.texts = {}
        self.images = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'pre' and a.get('class') == 'caption-text':
            self.active = a['data-caption-id']
            assert self.active not in self.texts
            self.texts[self.active] = ''
        if tag == 'img':
            self.images.append(a['src'])

    def handle_endtag(self, tag):
        if tag == 'pre':
            self.active = None

    def handle_data(self, value):
        if self.active is not None:
            self.texts[self.active] += value


def main():
    receipt = json.loads((CORRECTED / 'complete.json').read_text())
    # Authenticate the existing consumer inputs; do not alter their receipts.
    for old in receipt['products']:
        current = identity(old['path'])
        assert current['bytes'] == old['bytes'] and current['sha256'] == old['sha256']
    evidence = json.loads((ROOT / 'evidence.json').read_text())
    summary = json.loads((CORRECTED / 'summary.json').read_text())
    assert {a['atom'] for a in evidence['atoms']} == set(ATOMS)
    assert len(summary['results']) == 32 and len(evidence['photos']) == 12
    expected_captions = {}
    image_inputs = []
    body = [f'''<header><p class="eyebrow">Swiss Landscape Signatures · evidence inspection</p>
<h1>Atoms, scene context and photographs</h1>
<p class="lede">Corrected caption contrasts for eight atoms, followed by the original illustrated photographs and their exact full-scene captions.</p>
<div class="stats"><span><b>8</b> atoms</span><span><b>13,374</b> Mapillary photographs in the contrast</span><span><b>2</b> caption families</span><span><b>12</b> illustrated photographs</span></div>
<p>{link(CORRECTED/'report.md', 'Corrected report')} · {link(CORRECTED/'summary.json', 'Result summary')} · {link(ROOT/'contrast_protocol.json', 'Frozen protocol')} · {link(ROOT/'evidence.json', 'Evidence and provenance')}</p></header>
<section class="notice"><strong>Scene context, not a label for an image part.</strong> These are descriptive associations from the existing caption-selected <b>image maximum</b> responses. They do not use the new full-corpus region means. Captions describe the whole photograph; the object they name may lie outside an atom’s activating regions. No name, landscape mask, causal claim or significance test is established here.</section>
<nav aria-label="Page sections"><a href="#context">Corrected context</a><a href="#photos">12 photographs / 24 captions</a><a href="#history">Historical term evidence</a><a href="#provenance">Provenance</a></nav>
<section id="context"><h2>Corrected creator-balanced context</h2>
<p><b>ON–OFF Δ presence</b> compares term prevalence for response &gt;0 versus response =0, in percentage points. Each arm separately gives equal weight to actual sequences within each creator, then to photographs within a sequence; only creators with both arms contribute to the difference.</p>
<p><b>Continuous r</b> uses the image response magnitude and binary term presence, centered within creator. It gives equal weight to sequences within creator and photographs within sequence, then averages creator covariance and variances equally. All creators remain, including constant-response creators. This controls creator offsets; sequence, place and season differences within creators remain.</p>
<p>Expansion and sequence are collection routes within the same Mapillary capture family. Gemma4 and Molmo2 are shown separately. The first three positive terms are shown below; expand a cell for the already-recorded top ten positive and negative terms. Every measured term remains in its linked table.</p>
<aside class="warning-box"><b>High ranks can be fragile.</b> Each term shows its photo and creator support. A “≤2 creators” badge is a display warning, not an exclusion rule. Rare phrases, geographic guesses such as “douro”, “lavaux” or “eiger”, and boilerplate such as “constant undivided attention” remain unvalidated model outputs. They are preserved verbatim; rank and a large r do not validate them.</aside>
<div class="atom-links">''' + ''.join(f'<a href="#atom-{a}">Atom {a}</a>' for a in ATOMS) + '</div>']
    for atom in ATOMS:
        rows = [r for r in summary['results'] if r['atom'] == atom]
        body.append(f'<article class="atom" id="atom-{atom}"><h3>Atom {atom}</h3><div class="table-wrap"><table><thead><tr><th>Family / route / support</th><th>ON–OFF Δ presence · top positive terms</th><th>Continuous within-creator r · top positive terms</th></tr></thead><tbody>')
        for item in rows:
            binary = item['on_off_support']; cont = item['continuous_support']
            route = item['route'].removeprefix('mapillary_')
            support = f'<b>{esc(item["family"])}</b><br>{esc(route)}<small>{cont["images"]:,} photos · {cont["sequences"]:,} sequences<br>{cont["creators"]:,} creators total<br>{binary["eligible_creators"]:,} creators with ON and OFF<br>{cont["response_varying_creators"]:,} with response variation</small>'
            if not binary['eligible_creators']:
                support += '<p class="badge warning">ON–OFF unsupported</p>'
            if not cont['response_varying_creators']:
                support += '<p class="badge warning">Constant response: r undefined</p>'
            support += '<p>' + link(item['results'], 'All signed terms · Parquet') + '</p>'
            body.append('<tr><td>' + support + '</td><td>' + contrast_cell(item, 'on_off_display', 'on_off_difference') + '</td><td>' + contrast_cell(item, 'continuous_display', 'continuous_r') + '</td></tr>')
        body.append('</tbody></table></div></article>')
    body.append('</section><section id="photos"><h2>Original illustrated photographs</h2><p>These are the twelve existing review examples for atoms 1314, 2615, 2985 and 3077, not a representative sample of the contrast cohort. They include other image sources. The original composites are shown unchanged. Each caption below is the exact stored full-scene text; Markdown markers and model guesses are retained.</p><div class="photos">')
    for photo in sorted(evidence['photos'], key=lambda p: (ATOMS.index(p['atom']), p['image_uid'])):
        p = Path(photo['illustrated_image']['path']); current = identity(p)
        assert current['sha256'] == photo['illustrated_image']['sha256']
        image_inputs.append(current)
        uid = photo['image_uid']
        body.append(f'<article class="photo"><h3>Atom {photo["atom"]} · {esc(photo["source"])}</h3><a href="{url(p)}"><img src="{url(p)}" loading="lazy" alt="Existing localization review composite for atom {photo["atom"]}, image {uid}"></a><p class="meta">UID <code>{uid}</code><br>Native row {photo["native_row"]:,} · STL type {esc(photo["stl_type"])}<br>Source ID <code>{esc(photo["original_source_fields"]["sample_key"])}</code></p>')
        for family in FAMILIES:
            caption = photo['captions'][family]
            assert caption['status'] == 'available'
            text = caption['record']['raw_text']; cid = uid + ':' + family
            expected_captions[cid] = text
            source = evidence['families'][family]['source']
            body.append(f'<details class="caption"><summary>{esc(family)} · exact full-scene caption</summary><pre class="caption-text" data-caption-id="{cid}">{esc(text)}</pre><p class="meta">{link(source["path"], "Original caption store")} · line {caption["source_line"]:,}<br>Family/model: {esc(caption["record"]["model"])} · channel: {esc(caption["record"]["channel"])}<br>Source SHA-256 <code>{esc(caption["source_file_sha256"])}</code></p></details>')
        body.append('</article>')
    body.append('</div></section><section id="history"><h2>Earlier term evidence, with its original limitations</h2><p>This historical analysis used a positive-geographic-member selector and image maxima. It did not balance actual creator or sequence. The displayed z values are copied from retained historical term rows, not new tests, validated names or per-term significance.</p>')
    body.append('<div class="table-wrap"><table><thead><tr><th>Atom / historical gate</th><th>Gemma4 retained terms · historical z</th><th>Molmo2 retained terms · historical z</th></tr></thead><tbody>')
    for atom in evidence['atoms']:
        status = f'<b>{atom["atom"]}</b><p>{esc(atom["missing_term_status"])}</p><small>{atom["caption_pool_active_images"]:,} active images in the older 35,825-photo caption pool</small>'
        cells = []
        for family in FAMILIES:
            terms0 = atom['per_family_top_retained_terms'][family]
            cells.append('<br>'.join(f'{esc(t["term"])} <b>{t["z_"+family]:.3f}</b>' for t in terms0) or 'Not tested by the historical selector; not evidence of no association.')
        body.append('<tr><td>' + status + '</td><td>' + cells[0] + '</td><td>' + cells[1] + '</td></tr>')
    body.append('</tbody></table></div><p>Atoms 3496, 13760 and 31096 are included in every corrected contrast above. Their missing historical term rows reflect the old geographic gate, despite sufficient active captions; the stored “underpowered” badge is not a valid explanation for their exclusion.</p><details><summary>All original evidence qualifications</summary><ul>' + ''.join('<li>' + esc(q) + '</li>' for q in evidence['qualifications']) + '</ul></details></section>')
    body.append('<section id="provenance"><h2>Provenance and scope</h2><p>Dictionary <code>' + esc(evidence['dictionary']['config']) + '</code>, epoch ' + str(evidence['dictionary']['epoch']) + '. Exact current cache and UID identities are pinned in the evidence record; no unrecorded historical decoder hash is asserted.</p>')
    for family in FAMILIES:
        f = evidence['families'][family]
        body.append(f'<details><summary>{esc(family)} source snapshot and completion status</summary><p>{esc(f["status"])}</p><p>{esc(f["retry_policy"])}</p><p>{link(f["source"]["path"], "Caption source")} · SHA-256 <code>{esc(f["source"]["sha256"])}</code></p><pre>{esc(json.dumps(f["headers"], indent=2, ensure_ascii=False))}</pre></details>')
    body.append('<p>20 arithmetic checks certify the corrected descriptive calculations. The first pilot generation is preserved; a protocol-conformance repair removed an unregistered variance floor before effect interpretation. This page consumes only the corrected generation.</p><p>' + ' · '.join([link(CORRECTED/'certificate.json','Arithmetic certificate'), link(CORRECTED/'conformance_repair.json','Repair record'),link(CORRECTED/'complete.json','Data receipt'),link(ROOT/'html_receipt.json','Separate HTML receipt')]) + '</p></section><footer>Deterministic evidence view · no new captions, terms, model fit, statistical selection or semantic labels.</footer>')
    css = '''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f4ef;color:#172824;font:16px/1.55 system-ui,sans-serif}main{max-width:1320px;margin:auto;padding:40px 28px}h1{font-size:clamp(30px,4vw,52px);line-height:1.12;letter-spacing:-.025em;margin:12px 0}h2{font-size:28px;margin-top:0}h3{font-size:21px}h4{font-size:14px;margin:14px 0 5px}.eyebrow{text-transform:uppercase;font-size:12px;letter-spacing:.13em;color:#5b6b62}.lede{font-size:20px;max-width:920px}a{color:#195d4d;text-underline-offset:3px}a:hover{color:#932c12}code{font:12px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}.stats{display:flex;gap:24px;flex-wrap:wrap;margin:25px 0}.stats b{display:block;font-size:30px}.stats span{font-size:13px}.notice,.warning-box{padding:18px 22px;border-left:4px solid #b18324;background:#fff9e9;margin:25px 0}nav,.atom-links{display:flex;gap:12px;flex-wrap:wrap}nav{padding:16px 0;border-top:1px solid #ccd5cb;border-bottom:1px solid #ccd5cb}nav a,.atom-links a{font-size:14px}.atom-links{margin:25px 0}.atom-links a{padding:6px 12px;border:1px solid #cbd7cc;border-radius:20px;text-decoration:none}section{scroll-margin-top:20px;margin:38px 0 54px}.atom{background:#fff;border:1px solid #dce1d8;border-radius:12px;overflow:hidden;margin:24px 0}.atom h3{padding:20px 22px;margin:0;background:#e9efe7}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th{text-align:left;background:#f0f3ed;color:#40594c}td,th{vertical-align:top;padding:16px 20px;border-bottom:1px solid #dfe5dd}td:first-child{width:24%}td{width:38%}small,.meta{display:block;color:#5a685e;font-size:12px;line-height:1.6}small{margin-top:4px}.muted{color:#66736a}.terms{list-style:none;padding:0;margin:0}.terms li{padding:4px 0 10px}.term{overflow-wrap:anywhere}.terms b{font-variant-numeric:tabular-nums;font-size:12px;white-space:nowrap;margin-left:6px}.badge{display:inline-block;border-radius:4px;padding:2px 5px;font-size:10px;line-height:1.6}.warning{background:#fff0c8;color:#805308}summary{cursor:pointer;color:#195d4d;font-size:13px;font-weight:600;padding:12px 0}details{border-top:1px solid #e1e6dd;margin-top:10px}details h4{color:#647367}.photos{display:grid;grid-template-columns:1fr 1fr;gap:22px}.photo{background:#fff;border:1px solid #dce1d8;border-radius:12px;padding:20px;min-width:0}.photo h3{margin:0 0 12px}.photo img{width:100%;height:auto;display:block;background:#e9ede7}.caption-text{white-space:pre-wrap;font:14px/1.65 system-ui,sans-serif;margin:0;padding:14px;background:#f4f6f0;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}footer{font-size:12px;color:#647367;padding:22px 0;border-top:1px solid #d7dfd3}@media(max-width:800px){main{padding:22px 14px}.photos{grid-template-columns:1fr}table{min-width:730px}td,th{padding:12px}h2{font-size:24px}.stats{gap:18px}}@media print{details{display:block}nav,.atom-links{display:none}body{background:white}main{max-width:none}.photo{break-inside:avoid}}'''
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Atom caption evidence · Swiss Landscape Signatures</title><style>' + css + '</style></head><body><main>' + ''.join(body) + '</main></body></html>\n'
    parsed = CaptionParser(); parsed.feed(document)
    assert parsed.texts == expected_captions and len(parsed.texts) == 24
    assert len(parsed.images) == 12 and len(set(parsed.images)) == 12
    output = ROOT / 'index.html'; temp = output.with_suffix('.html.tmp'); temp.write_text(document); temp.replace(output)
    html_receipt = {'scope': 'Deterministic presentation only; no statistical changes or new fits.', 'script': identity(__file__), 'inputs': [identity(ROOT/'evidence.json'), identity(CORRECTED/'summary.json'), identity(CORRECTED/'complete.json')], 'images': image_inputs, 'output': identity(output), 'checks': {'atoms': ATOMS, 'context_rows': 32, 'illustrated_photographs': 12, 'verbatim_caption_roundtrips': 24, 'all_corrected_product_hashes_verified': True, 'all_image_hashes_verified': True}}
    r = ROOT / 'html_receipt.json'; t = r.with_suffix('.json.tmp'); t.write_text(json.dumps(html_receipt, indent=2)+'\n'); t.replace(r)
    print(json.dumps({'output': str(output), 'bytes': output.stat().st_size, 'checks': html_receipt['checks']}, indent=2))


if __name__ == '__main__':
    main()
