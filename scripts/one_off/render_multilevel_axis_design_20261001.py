"""Render the multilevel-axis design and link its separately measured pilot."""
from pathlib import Path
import hashlib
import html
import json
import os
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'v2/multilevel_axis_model_design_20261001.md'
ATLAS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001'
OUT = ATLAS / 'multilevel_design'


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = SOURCE.read_text()
    content = BeautifulSoup(MarkdownIt('commonmark').enable('table').render(raw), 'html.parser')
    toc = []
    for h in content.find_all('h2'):
        key = re.sub(r'[^a-z0-9]+', '-', h.get_text().lower()).strip('-')
        h['id'] = key
        toc.append(f'<a href="#{key}">{html.escape(h.get_text())}</a>')
    for a in content.find_all('a', href=True):
        href = a['href']
        if not urlsplit(href).scheme and not href.startswith('#'):
            parts = urlsplit(href)
            path = (SOURCE.parent / parts.path).resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            a['href'] = ('atom_readiness.html' if path.name == 'atom_readiness_review_20261001.md' else os.path.relpath(path, OUT)) + ('#'+parts.fragment if parts.fragment else '')
    for table in content.find_all('table'):
        wrapper = content.new_tag('div', attrs={'class': 'table-scroll'})
        table.wrap(wrapper)
    css = '''
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f2eb;color:#20372e;font:16px/1.65 system-ui,sans-serif}
    main{max-width:1180px;margin:auto;padding:34px 38px 80px}a{color:#176a62;text-underline-offset:3px}h1,h2,h3{font-family:Georgia,serif;font-weight:normal;line-height:1.18}
    h1{font-size:46px;max-width:960px;margin:25px 0}h2{font-size:30px;margin-top:52px;scroll-margin-top:24px}p,li{max-width:1000px}
    li{margin:9px 0}.eyebrow{font-size:12px;letter-spacing:.1em;text-transform:uppercase}.status{background:#e6edde;border-left:4px solid #71875c;padding:18px 23px}
    .chain{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:14px;align-items:center;margin:24px 0}.level{background:white;border:1px solid #c9d4c6;padding:20px;align-self:stretch}
    .level b{display:block;font-size:19px}.level small{display:block;margin-top:10px;font-size:14px}.arrow{font-size:28px;color:#667e50}
    .outputs{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0 24px}.outputs>div{padding:19px;background:#e0e9e2;border-top:3px solid #367b69}.outputs>div:last-child{background:#eee6d5;border-color:#a47b42}
    .outputs b{display:block}nav{display:grid;grid-template-columns:1fr 1fr;gap:7px 28px;padding:22px;background:#e9ede4;margin:22px 0}
    .table-scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;min-width:740px;background:#ffffff66}td,th{padding:14px;vertical-align:top;text-align:left;border-bottom:1px solid #cdd7c7}th{background:#e2e9dc}
    code{font:13px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#e5e9e0;padding:20px;border-left:3px solid #779074;overflow:auto}
    footer{font-size:12px;border-top:1px solid #bcccb5;margin-top:45px;padding-top:15px}figure{margin:26px 0}figcaption{font-size:13px;color:#566855}
    @media(max-width:760px){main{padding:22px 18px}h1{font-size:34px}h2{font-size:27px}.chain{display:flex;flex-direction:column;align-items:stretch}.arrow{text-align:center;line-height:1}.outputs,nav{grid-template-columns:1fr}}
    @media print{body{background:white}main{padding:0}nav{display:none}.table-scroll{overflow:visible}table{min-width:0}h2{break-after:avoid}tr{break-inside:avoid}}
    '''
    diagram = '''<figure aria-label="Specified joint model and its two distinct outputs">
    <div class="chain"><div class="level"><b>Retained token fields</b><small>Full sparse atoms<br>Every original position<br>Observed mask support</small></div><div class="arrow" aria-hidden="true">↔</div>
    <div class="level"><b>Scenes and captures</b><small>Shared content and arrangement<br>View-specific variation<br>Dependent observations</small></div><div class="arrow" aria-hidden="true">↔</div>
    <div class="level"><b>Geographic recurrence</b><small>Continuous spatial dependence<br>Variable strength and range<br>Unrestricted scene differences</small></div></div>
    <div class="outputs"><div><b>Visual-only measurement</b>The photograph supplies its score. Coordinates and neighboring observations are absent at scoring time.</div>
    <div><b>Geographic estimate</b>Other captures inform a place estimate. Uncertainty, local variation and capture composition remain visible.</div></div>
    <figcaption>Finished model specification, not fitted results. Two arrows indicate joint estimation, not independent votes. Atoms describe patches; they are not an extra sampling level.</figcaption></figure>'''
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Joint visual axes: research and model design</title><style>{css}</style></head><body><main>
    <a href="../index.html">← Neighborhood atlas</a><p class="eyebrow">Research design · 1 October 2026</p>
    <div class="status"><b>Scientific design complete for implementation.</b> The bounded pilot is complete; the new joint instrument is not yet built or fitted. <a href="content_configuration_pilot/index.html">Inspect pilot results</a> · <a href="retained_qualification/index.html">Retained-token qualification</a>. Existing national axes remain the baseline.</div>
    {diagram}<nav aria-label="Contents">{''.join(toc)}</nav>{content}
    <footer>Generated from <a href="{os.path.relpath(SOURCE,OUT)}">the versioned repository design</a>. Source SHA-256: {hashlib.sha256(raw.encode()).hexdigest()}. No external scripts or fonts.</footer></main></body></html>'''
    audit_path = ROOT/'v2/atom_readiness_review_20261001.md'
    audit = BeautifulSoup(MarkdownIt('commonmark').enable('table').render(audit_path.read_text()),'html.parser')
    for a in audit.find_all('a',href=True):
        parts = urlsplit(a['href'])
        if not parts.scheme and parts.path:
            local = (audit_path.parent/parts.path).resolve()
            assert local.exists(), local
            a['href'] = os.path.relpath(local,OUT)+('#'+parts.fragment if parts.fragment else '')
    for table in audit.find_all('table'):
        table.wrap(audit.new_tag('div',attrs={'class':'table-scroll'}))
    (OUT/'atom_readiness.html').write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Atom readiness: evidence and limitations</title><style>{css}</style></head><body><main><a href="index.html">← Revised model design</a>{audit}<footer>Source: <a href="{os.path.relpath(audit_path,OUT)}">repository atom-readiness review</a>. Bounded diagnostic; no new model fitted.</footer></main></body></html>')
    target = OUT / 'index.html'
    target.write_text(page)
    atlas = BeautifulSoup((ATLAS/'index.html').read_text(), 'html.parser')
    old = atlas.find(id='multilevel-design-link')
    if old:
        old.decompose()
    aside = BeautifulSoup('<aside id="multilevel-design-link"><p><a href="multilevel_design/index.html"><b>Joint patch, scene and geographic axes: finished specification →</b></a> <small>Finished specification; new model not yet fitted.</small></p></aside>', 'html.parser').aside
    atlas.main.insert(0, aside)
    (ATLAS/'index.html').write_text(str(atlas))
    parsed = BeautifulSoup(page, 'html.parser')
    ids = {x['id'] for x in parsed.find_all(id=True)}
    checked = 0
    for a in parsed.find_all('a', href=True):
        href = a['href']
        if href.startswith('#'):
            assert href[1:] in ids, href
        elif not urlsplit(href).scheme:
            assert (OUT/urlsplit(href).path).resolve().exists(), href
        checked += 1
    receipt = dict(status='design_complete_for_implementation', source=str(SOURCE), source_sha256=hashlib.sha256(raw.encode()).hexdigest(), renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), links_checked_for_local_resolution_or_external_syntax=checked, tables=len(parsed.find_all('table')), pilot_model_fitted=True, joint_model_fitted=False, browser_visual_check='not_performed', output=str(target))
    (OUT/'render_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    run()
