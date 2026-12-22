#!/usr/bin/env python3
"""Render an already-computed national structure synthesis as a static report bundle.

This module only presents supplied results. It does not fit a model, select or
rank candidates, infer scientific acceptance, assign landscape names, fetch
images, or start a service. Every candidate gets a compact index row and a
linked detail page, in input order. Only explicitly supplied overview candidate
IDs get illustrated cards on the index; that choice is not an eligibility cap.
Search and status filters are optional; navigation works without JavaScript.
Photographs and evidence_path values are local relative paths resolved from the
output HTML directory. Keep the generated page/asset folders, JSON sidecar and
photographs with the index when sharing the report bundle.

Python: render_report(report: dict, output: Path) -> Path
CLI:    python national_structure_report.py report.json --output index.html
Sample: python national_structure_report.py --sample /tmp/report.schema.json

Top-level contract:
  summary: string or {title, headline, narrative, scope, statistics: {...}}
  findings: list of strings or {title, narrative, status?, evidence?}
  candidates: list of {
    id, conditions: [{axis: zero_based_int, pole: high|low, terms: [str|dict]}],
    discovery: {count, lift, ...}, check: {count, lift, ...}, metrics: {...},
    photos: [{path, role, capture_id, source, caption, support_fraction?, ...}],
    narrative: str, title?: str (supplied verbatim measured-term heading),
    status?: str, category?: str, category_label?: str,
    source_support?: {...}, sensitivity?: [...], controls?: {...},
    limitations?: [...], provenance?: {...}, evidence_path?: "evidence/id.json"
  }
  overview_candidate_ids: list of candidate IDs to illustrate on the index
  additional_to_individual_axes: optional string or list of supplied findings
  limitations: list of strings or evidence objects
  provenance: arbitrary JSON object

Optional top-level title, generated_at, status, failures and methods are shown.
Candidate terms are displayed verbatim as associations, never converted into
invented interpretive names. Counts/lifts absent from input stay unavailable.
Additional evidence fields are retained in per-candidate JSON and a full JSON
sidecar. Shared global provenance appears only on the index and JSON sidecar.
SAMPLE_REPORT below is a schema illustration with intentionally fictitious
numbers, not a result of the national analysis.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit


SAMPLE_REPORT = {
    "schema": "national-structure-synthesis-v1",
    "title": "Schema illustration only; not an analytical result",
    "generated_at": "YYYY-MM-DDTHH:MM:SSZ",
    "status": "schema_example",
    "summary": {
        "headline": "Replace this text with the computed synthesis.",
        "narrative": "Explain what the automated analysis established and what failed.",
        "scope": "State the exact representation, population, split and eligible units.",
        "statistics": {"candidates_tested": 0, "candidates_retained": 0},
    },
    "findings": [{
        "title": "A measured finding, with its scope",
        "narrative": "Supply the result and its interpretation, without inventing landscape names.",
        "status": "illustration_only",
        "evidence": {"candidate_ids": ["example-001"], "check": "Replace with measured evidence."},
    }],
    "additional_to_individual_axes": [{
        "title": "What the joint analysis adds beyond the individual directions",
        "narrative": "Supply the measured incremental finding, including when a combination merely restates an individual direction.",
        "evidence": {"comparison": "Insert the actual constituent-only controls and conditional baseline."},
    }],
    "overview_candidate_ids": ["example-001"],
    "candidates": [{
        "id": "example-001",
        "title": "verbatim measured phrase",
        "evidence_path": "evidence/example-001.json",
        "conditions": [
            {"axis": 0, "pole": "high", "terms": ["verbatim measured phrase"], "threshold": 0.1},
            {"axis": 1, "pole": "low", "terms": [{"term": "another measured phrase", "z": 1.2}], "threshold": -0.2},
        ],
        "discovery": {"count": 100, "n": 1000, "lift": 1.25},
        "check": {"count": 30, "n": 400, "lift": 1.1},
        "metrics": {"known_groups": 20, "blocks": 12, "retained_support_mean": 0.85},
        "source_support": [{"source": "example source", "count": 30, "mean_support": 0.85}],
        "sensitivity": [{"tail": 0.05, "check_count": 12, "check_lift": 1.08}],
        "controls": {"description": "Supply near-miss, source, support and other measured control results."},
        "photos": [{"path": "photos/example.jpg", "role": "joint_check", "capture_id": 123,
                    "source": "example source", "support_fraction": 0.85,
                    "caption": "Describe only what was actually assessed in this photograph."},
                   {"path": "photos/example-a-only.jpg", "role": "a_only", "capture_id": 456,
                    "source": "example source", "caption": "Constituent-only example: A passes and B does not."},
                   {"path": None, "role": "b_only", "capture_id": 789,
                    "source": "example source", "caption": "The B-without-A photograph is unavailable and remains explicit."}],
        "narrative": "Replace with a completed candidate-level synthesis and its counterevidence.",
        "status": "illustration_only",
        "category": "schema_example",
        "category_label": "Schema example only",
        "limitations": ["These values are fictitious schema examples."],
    }],
    "failures": [{"title": "Failed or unsupported analyses", "narrative": "Include the relevant denominators and failure reasons."}],
    "limitations": ["This sample must never be presented as research findings."],
    "provenance": {"input_bindings": {}, "analysis_registration": "", "software": {}, "selection_rule": ""},
}


CSS = r"""
:root{--paper:#f5f4ee;--white:#fffefa;--ink:#25302b;--muted:#667069;--line:#d7ddd2;--green:#294e3c;--pale:#e7ede3;--rust:#935332;--serif:Georgia,'Times New Roman',serif;--sans:Arial,Helvetica,sans-serif}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.65 var(--sans)}a{color:var(--green);text-underline-offset:3px}h1,h2,h3,h4,p{margin-top:0}h1{font:clamp(37px,5vw,66px)/1.08 var(--serif);letter-spacing:-1.8px;margin-bottom:20px;max-width:1100px}h2{font:31px/1.2 var(--serif);letter-spacing:-.5px;margin-bottom:18px}h3{font:23px/1.25 var(--serif);margin-bottom:13px}h4{font-size:13px;font-weight:600;margin:0 0 8px}p{margin-bottom:14px}button,input,select{font:inherit}button,input,select,a,summary{outline-offset:4px}button:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible{outline:2px solid var(--green)}[hidden]{display:none!important}.skip{position:absolute;top:-70px;left:18px;background:var(--white);padding:10px;z-index:9}.skip:focus{top:10px}.masthead{padding:23px 4vw;display:flex;justify-content:space-between;gap:20px;border-bottom:1px solid var(--line);font-size:12px;color:var(--muted)}.brand{display:flex;align-items:center;gap:12px;color:var(--ink)}.brand b{font:22px var(--serif);display:grid;place-items:center;width:42px;height:42px;border:1px solid var(--green);color:var(--green)}.brand strong{font-weight:500}.brand small{display:block;color:var(--muted);font-size:10px}.masthead>div:last-child{text-align:right;align-self:center;font-size:10px}.layout{max-width:1660px;margin:auto;padding:0 4vw 70px}.hero{padding:48px 0 30px;max-width:1100px}.eyebrow{font-size:10px;text-transform:uppercase;letter-spacing:1.8px;color:var(--muted);margin:0 0 12px;font-weight:600}.lede{font-size:19px;line-height:1.55;color:#485b4d;max-width:1000px}.scope{border-left:3px solid #aebfa2;padding:5px 0 5px 18px;color:var(--muted);font-size:13px;max-width:980px;margin-top:19px}.nav{display:flex;gap:25px;flex-wrap:wrap;padding:13px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin-bottom:33px}.nav a{font-size:12px;text-decoration:none}.nav a:hover{text-decoration:underline}.stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px;margin:22px 0 30px}.stat{padding:15px 18px;background:var(--pale);border:1px solid #d4ddce}.stat strong{font:27px/1.2 var(--serif);display:block;margin-bottom:6px}.stat span{font-size:11px;color:var(--muted)}.section{margin-top:40px;scroll-margin-top:25px}.section-heading{display:flex;justify-content:space-between;gap:20px;align-items:baseline}.section-heading p{font-size:12px;color:var(--muted);max-width:600px}.finding-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.finding{background:var(--white);border:1px solid var(--line);padding:23px;min-width:0}.finding>p:last-child{margin-bottom:0}.finding p{font-size:14px}.finding h3{font-size:24px}.status{display:inline-block;font-size:10px;border:1px solid #c2cfb8;color:var(--green);padding:3px 8px;border-radius:3px;line-height:1.5;overflow-wrap:anywhere}.finding .status{margin-bottom:12px}.failure-list{border-left:3px solid var(--rust);padding-left:20px}.failure-list .finding{border:0;border-bottom:1px solid var(--line);background:none;padding:0 0 18px;margin-bottom:22px}.small{font-size:12px;color:var(--muted);line-height:1.6}.empty{padding:18px;border:1px dashed var(--line);font-size:13px;color:var(--muted)}.filterbar{background:var(--pale);border:1px solid var(--line);padding:16px 18px;display:grid;grid-template-columns:minmax(200px,1fr) 220px auto;gap:17px;align-items:end;margin:20px 0 14px}.filterbar label{font-size:11px;color:var(--muted);display:flex;flex-direction:column;gap:5px}.filterbar input,.filterbar select{width:100%;min-width:0;padding:9px 10px;background:var(--white);border:1px solid #b8c7af;border-radius:3px;color:var(--ink);font-size:12px}.filterbar button,.copy-button{border:1px solid #a9bb9b;background:var(--white);color:var(--green);border-radius:3px;padding:9px 13px;font-size:12px;cursor:pointer}.filterbar button:hover,.copy-button:hover{background:#f3f7eb}.filter-count{font-size:11px;color:var(--muted);margin-bottom:12px}.table-wrap{overflow:auto;max-width:100%;margin:12px 0 20px}table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}th{text-align:left;font-weight:500;color:var(--muted);font-size:10px;padding:10px 14px 10px 0;border-bottom:1px solid #b8c6af;white-space:nowrap}td{padding:10px 14px 10px 0;border-bottom:1px solid #e0e5d9;vertical-align:top}td:last-child,th:last-child{padding-right:0}.overview-table{min-width:730px}.overview-table td:first-child{font-weight:600}.overview-table .condition-short{max-width:360px;font-size:11px;line-height:1.65}.metric-number{white-space:nowrap}.candidate{border-top:2px solid var(--green);padding:27px 0 34px;margin:27px 0 0;scroll-margin-top:24px}.candidate-heading{display:flex;justify-content:space-between;align-items:baseline;gap:25px}.candidate-heading h3{font-size:32px;margin-bottom:10px;overflow-wrap:anywhere}.candidate-heading>a{font-size:11px;white-space:nowrap}.candidate .narrative{max-width:1060px;font-size:16px;line-height:1.75;margin:20px 0}.conditions{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:13px;margin:18px 0}.condition{border:1px solid var(--line);background:#eef2e7;padding:15px 18px;min-width:0}.condition strong{font-size:12px;font-weight:600}.condition p{font-size:12px;margin:8px 0 0;line-height:1.7;overflow-wrap:anywhere}.condition small{font-size:10px;color:var(--muted);display:block;margin-top:6px}.split-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:21px 0}.split{border:1px solid var(--line);background:var(--white);padding:19px 22px}.split h4{font:23px var(--serif);margin-bottom:12px}.split-numbers{display:flex;gap:35px;flex-wrap:wrap}.split-numbers strong{font:28px var(--serif);display:block}.split-numbers span{font-size:10px;color:var(--muted)}.split>.small{margin:13px 0 0}.evidence-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:19px;margin:23px 0}.evidence{min-width:0;background:#fafaf4;border:1px solid var(--line);padding:17px 20px}.evidence h4{font-weight:500;font-size:14px}.facts{display:grid;grid-template-columns:minmax(140px,.8fr) minmax(140px,1.2fr);margin:0;font-size:12px;gap:0}.facts dt{padding:7px 12px 7px 0;color:var(--muted);border-bottom:1px solid #e1e5d9;overflow-wrap:anywhere}.facts dd{padding:7px 0;margin:0;border-bottom:1px solid #e1e5d9;overflow-wrap:anywhere}.facts .facts{font-size:11px;grid-template-columns:1fr 1fr}.evidence-list{font-size:12px;padding-left:18px;margin:0}.evidence-list>li+li{margin-top:12px}.evidence-list p{font-size:12px}.evidence-table{font-size:11px;min-width:350px}.role-heading{display:flex;justify-content:space-between;align-items:baseline;gap:20px;margin:25px 0 12px}.role-heading h4{font:22px var(--serif);margin:0}.role-heading span{font-size:10px;color:var(--muted)}.photos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}.photo{border:1px solid var(--line);background:var(--white);margin:0;min-width:0}.photo-stage{aspect-ratio:1.48;background:#e4e7dd;position:relative;display:grid;place-items:center;overflow:hidden}.photo-stage>a{display:block;width:100%;height:100%;position:absolute;inset:0}.photo-stage img{width:100%;height:100%;object-fit:contain;background:#202821;display:block}.missing{padding:18px;font-size:12px;text-align:center;color:var(--muted);max-width:250px}.missing strong{display:block;margin-bottom:5px;font-weight:500;color:var(--ink)}.photo figcaption{padding:12px 14px}.photo .identity{font-size:11px;font-weight:600;margin-bottom:5px;overflow-wrap:anywhere}.photo .meta{font-size:10px;color:var(--muted);margin-bottom:8px;overflow-wrap:anywhere}.photo .caption{font-size:12px;line-height:1.65;margin:0}.photo details{margin-top:9px}.photo summary{font-size:10px}.photo .facts{font-size:10px;grid-template-columns:1fr 1fr}.candidate-limitations{padding:14px 18px;border-left:3px solid var(--rust);background:#f0ebe1;margin:22px 0;font-size:12px}.candidate-limitations h4{font-size:12px}.candidate-limitations ul{margin-bottom:0}.limitations{background:#ebece3;border:1px solid var(--line);padding:24px}.limitations>ul{padding-left:20px;margin:0}.limitations li+li{margin-top:10px}details{margin:15px 0}summary{cursor:pointer;font-size:12px;font-weight:500}details[open]>summary{margin-bottom:13px}pre{font:11px/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#eaece2;padding:17px;max-height:460px;overflow:auto;margin:10px 0}.machine-data{border-top:1px solid var(--line);padding-top:20px}.machine-data textarea{width:100%;height:260px;font:11px/1.5 ui-monospace,monospace;border:1px solid #b6c5ad;background:var(--white);padding:12px;resize:vertical;color:var(--ink)}.copy-status{font-size:11px;color:var(--muted);margin-left:12px}.footer{max-width:1660px;margin:auto;border-top:1px solid var(--line);padding:22px 4vw;font-size:11px;color:var(--muted)}.js-only{display:none}.js .js-only{display:block}.js .filterbar{display:grid}button.print{background:none;border:0;color:var(--green);font-size:11px;text-decoration:underline;cursor:pointer;padding:0}
@media(min-width:1450px){.photos{grid-template-columns:repeat(5,minmax(0,1fr))}}@media(max-width:1000px){.photos{grid-template-columns:repeat(3,minmax(0,1fr))}.evidence-grid{gap:12px}.evidence{padding:14px}.facts{grid-template-columns:1fr 1fr}}@media(max-width:700px){.layout{padding:0 5vw 45px}.masthead{padding:18px 5vw}.masthead>div:last-child{max-width:150px}.hero{padding-top:32px}.lede{font-size:16px}h1{letter-spacing:-1px}.finding-grid,.evidence-grid{grid-template-columns:1fr}.finding{padding:19px}.section-heading{display:block}.filterbar{grid-template-columns:1fr 1fr;gap:10px}.filterbar label:first-child{grid-column:1/3}.filterbar button{height:36px}.photos{grid-template-columns:repeat(2,minmax(0,1fr));gap:11px}.split{padding:16px}.split-numbers{gap:13px}.split-numbers strong{font-size:25px}.candidate-heading h3{font-size:27px}.candidate-heading{gap:15px}.candidate .narrative{font-size:14px}.conditions{grid-template-columns:1fr}.photo figcaption{padding:10px}.photo .caption{font-size:11px}.section{margin-top:32px}.nav{gap:17px}.limitations{padding:20px}}@media(max-width:420px){.photos,.split-grid{grid-template-columns:1fr}.photo-stage{aspect-ratio:1.6}.candidate-heading{display:block}.candidate-heading>a{display:inline-block;margin-bottom:10px}.masthead>div:last-child{display:none}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}@media print{body{background:white;color:#111;font-size:10pt}.masthead,.layout,.footer{padding-left:0;padding-right:0;max-width:none}.hero{padding-top:20px}h1{font-size:30pt}.nav,.js-only,.filterbar,.filter-count,.candidate-heading>a,.machine-data{display:none!important}.candidate[hidden],tr[hidden]{display:revert!important}.candidate{break-before:auto}.finding,.photo,.split{break-inside:avoid}.photos{grid-template-columns:repeat(3,minmax(0,1fr))}.photo-stage{aspect-ratio:1.5}.evidence{break-inside:avoid}.section{margin-top:25px}.table-wrap{overflow:visible}table{font-size:9pt}.overview-table{min-width:0}.candidate-raw{display:none}.footer{font-size:8pt}}
"""


JS = r"""
(() => {
  'use strict';
  document.documentElement.classList.add('js');
  const search = document.getElementById('candidate-search');
  const status = document.getElementById('candidate-status');
  const rows = [...document.querySelectorAll('tr[data-candidate-index]')];
  function filter() {
    const query = search.value.trim().toLocaleLowerCase(), chosen = status.value;
    let shown = 0;
    rows.forEach(row => {
      const show = (!query || row.dataset.search.includes(query)) && (!chosen || row.dataset.status === chosen);
      row.hidden = !show; if (show) shown++;
    });
    document.getElementById('candidate-count').textContent = `${shown.toLocaleString()} of ${rows.length.toLocaleString()} retained candidates shown. Filtering changes only this inventory; overview illustrations remain visible.`;
    document.getElementById('no-filter-matches').hidden = shown > 0;
  }
  if (search && status) {
    search.addEventListener('input', filter); status.addEventListener('change', filter);
    document.getElementById('reset-filter').addEventListener('click', () => { search.value = ''; status.value = ''; filter(); });
  }
  document.querySelectorAll('.photo img').forEach(img => {
    const failed = () => {
      const stage = img.closest('.photo-stage');
      stage.querySelector('a').hidden = true;
      stage.querySelector('.missing').hidden = false;
    };
    img.addEventListener('error', failed); if (img.complete && !img.naturalWidth) failed();
  });
  document.getElementById('print-report')?.addEventListener('click', () => window.print());
  const copy = document.getElementById('copy-report');
  copy?.addEventListener('click', async () => {
    const area = document.getElementById('report-json'), message = document.getElementById('copy-status');
    try {
      if (!navigator.clipboard?.writeText) throw new Error('clipboard unavailable');
      await navigator.clipboard.writeText(area.value); message.textContent = 'Complete report JSON copied.';
    } catch (_) {
      area.focus(); area.select(); area.setSelectionRange(0, area.value.length);
      message.textContent = 'Complete JSON selected. Press Ctrl+C (Command+C on Mac) to copy.';
    }
  });
})();
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _finite(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _display(value: Any) -> str:
    if value is None:
        return "Not supplied"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if _finite(value):
        if isinstance(value, int):
            return f"{value:,}"
        return f"{value:,.5g}"
    return str(value)


def _count(value: Any) -> str:
    return f"{value:,.0f}" if _finite(value) else "Unavailable"


def _lift(value: Any) -> str:
    return f"{value:.3g}×" if _finite(value) else "Unavailable"


def _label(key: Any) -> str:
    return str(key).replace("_", " ").strip().capitalize()


def _reported_label(record: dict) -> str:
    """Prefer supplied prose; otherwise humanize a code without adding meaning."""
    supplied = record.get("category_label") or record.get("status_label")
    return str(supplied) if supplied else _label(record.get("category", record.get("status", "Category not supplied")))


def _category_code(record: dict) -> str:
    return str(record.get("category", record.get("status", "Category not supplied")))


def _paragraphs(text: Any, cls: str = "") -> str:
    if text is None or text == "":
        return ""
    text = str(text)
    return "".join(f'<p{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>{_esc(part).replace(chr(10), "<br>")}</p>'
                   for part in text.split("\n\n") if part.strip())


def _evidence(value: Any, depth: int = 0) -> str:
    """Present all supplied scalar, tabular or nested evidence without slicing."""
    if depth > 4:
        return f"<pre>{_esc(_json(value))}</pre>"
    if isinstance(value, dict):
        if not value:
            return '<p class="small">No values supplied.</p>'
        return '<dl class="facts">' + "".join(
            f'<dt>{_esc(_label(k))}</dt><dd>{_evidence(v, depth + 1)}</dd>' for k, v in value.items()) + '</dl>'
    if isinstance(value, list):
        if not value:
            return '<span class="small">No entries supplied.</span>'
        if all(isinstance(row, dict) for row in value):
            keys = list(dict.fromkeys(key for row in value for key in row))
            if keys and all(not isinstance(v, (dict, list)) for row in value for v in row.values()):
                head = "".join(f"<th scope='col'>{_esc(_label(k))}</th>" for k in keys)
                body = "".join('<tr>' + ''.join(f'<td>{_esc(_display(row.get(k)))}</td>' for k in keys) + '</tr>' for row in value)
                return f'<div class="table-wrap"><table class="evidence-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
        return '<ul class="evidence-list">' + ''.join(f'<li>{_evidence(v, depth + 1)}</li>' for v in value) + '</ul>'
    return _esc(_display(value))


def _findings(items: Any) -> str:
    if isinstance(items, (str, dict)):
        items = [items]
    cards = []
    for item in items or []:
        if isinstance(item, dict):
            title = item.get("title") or item.get("headline")
            title_html = f'<h3>{_esc(title)}</h3>' if title else ''
            badge = f'<span class="status">{_esc(_reported_label(item))}</span>' if item.get("status") else ''
            text = item.get("narrative", item.get("text", item.get("finding", "")))
            evidence = f'<details class="finding-evidence"><summary>Supporting measurements</summary>{_evidence(item["evidence"])}</details>' if item.get("evidence") is not None else ''
            extras = {k: v for k, v in item.items() if k not in {"title", "headline", "status", "narrative", "text", "finding", "evidence"}}
            cards.append(f'<article class="finding">{badge}{title_html}{_paragraphs(text)}{evidence}{_evidence(extras) if extras else ""}</article>')
        else:
            cards.append(f'<article class="finding">{_paragraphs(item)}</article>')
    return ''.join(cards) or '<p class="empty">No findings were supplied to this renderer.</p>'


def _conditions(candidate: dict) -> list[dict]:
    conditions = candidate.get("conditions", candidate.get("definition", {}).get("conditions", []))
    if not isinstance(conditions, list) or any(not isinstance(c, dict) for c in conditions):
        raise ValueError(f"Candidate {candidate.get('id', '?')} conditions must be a list of objects")
    return conditions


def _axis_number(condition: dict) -> str:
    if condition.get("axis_number") is not None:
        return str(condition["axis_number"])
    axis = condition.get("axis")
    return str(int(axis) + 1) if isinstance(axis, int) and not isinstance(axis, bool) and axis >= 0 else "unavailable"


def _terms(condition: dict) -> list[str]:
    terms = condition.get("terms", [])
    if isinstance(terms, str):
        return [terms]
    return [str(term.get("term", "")) if isinstance(term, dict) else str(term) for term in terms or []]


def _condition_short(conditions: list[dict]) -> str:
    return " + ".join(f"Direction {_axis_number(c)} · {c.get('pole', 'pole unavailable')}" for c in conditions) or "No conditions supplied"


def _condition_cards(conditions: list[dict]) -> str:
    cards = []
    for i, condition in enumerate(conditions):
        terms = " · ".join(_terms(condition)) or "No measured terms supplied"
        threshold = f'<small>Recorded threshold: {_esc(_display(condition["threshold"]))}</small>' if "threshold" in condition else ''
        cards.append(f'<div class="condition"><strong>{chr(65 + i)} · Direction {_esc(_axis_number(condition))} · {_esc(condition.get("pole", "pole unavailable"))}</strong><p>{_esc(terms)}</p>{threshold}</div>')
    return '<div class="conditions">' + ''.join(cards) + '</div>'


def _split(candidate: dict, key: str) -> dict:
    value = candidate.get(key, candidate.get("splits", {}).get(key, {}))
    return value if isinstance(value, dict) else {}


def _split_card(name: str, data: dict, compact: bool = False) -> str:
    count = data.get("count", data.get("joint_count"))
    metadata = {k: v for k, v in data.items() if k not in {"count", "joint_count", "lift"}}
    extra = f'<details><summary>Population, support and remaining measurements</summary>{_evidence(metadata)}</details>' if metadata and not compact else ''
    return f'<section class="split"><h4>{_esc(name)}</h4><div class="split-numbers"><div><strong>{_count(count)}</strong><span>matching captures</span></div><div><strong>{_lift(data.get("lift"))}</strong><span>stratified-independence lift</span></div></div>{extra}</section>'


def _local_image_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or value.startswith(("/", "\\")) or "\\" in value or any(ord(c) < 32 for c in value):
        return None
    return quote(value, safe="/%._-~")


ROLE_LABELS = {
    "joint_discovery": "Joint matches · discovery", "joint_check": "Joint matches · separate check",
    "representative": "Representative photographs", "near_miss": "Near misses",
    "joint": "All conditions together",
    "a_only": "Constituent-only · A without B", "b_only": "Constituent-only · B without A",
    "counterexample": "Counterexamples", "control": "Control photographs",
}
ROLE_DESCRIPTIONS = {
    "joint": "All selected conditions pass in the capture profile. Inspect the photograph to assess the visible relationship.",
    "joint_discovery": "All selected conditions pass in the discovery capture profile.",
    "joint_check": "All selected conditions pass in a separate-check capture profile.",
    "a_only": "Condition A passes and B fails. This is a control on profile scores, not a claim that a physical landscape element is absent.",
    "b_only": "Condition B passes and A fails. Compare this constituent-only control with the joint examples.",
}


def _photo(photo: dict, path_prefix: str = "") -> str:
    path = _local_image_path(photo.get("path"))
    if path:
        path = path_prefix + path
    capture = photo.get("capture_id", "identity unavailable")
    caption = photo.get("caption", "")
    source = photo.get("source", "source unavailable")
    support = photo.get("support_fraction")
    metadata = [str(source)]
    if _finite(support):
        metadata.append(f"{100 * support:.1f}% retained support")
    if photo.get("supported_views") is not None:
        metadata.append(f"{_display(photo['supported_views'])} supported views")
    if photo.get("global_index") is not None:
        metadata.append(f"view row {_display(photo['global_index'])}")
    missing = '<div class="missing"{hidden}><strong>Photograph unavailable</strong>The capture and its evidence remain in this report; no substitute is shown.</div>'
    if path:
        alt = f"Capture {capture}, {ROLE_LABELS.get(str(photo.get('role', '')), str(photo.get('role', 'photograph')))}. {caption}"
        image = f'<a href="{_esc(path)}"><img src="{_esc(path)}" alt="{_esc(alt)}" loading="lazy" decoding="async"></a>' + missing.format(hidden=' hidden')
    else:
        image = missing.format(hidden='')
    extras = {k: v for k, v in photo.items() if k not in {"path", "role", "capture_id", "source", "caption", "support_fraction", "supported_views", "global_index"}}
    detail = f'<details><summary>Additional photograph evidence</summary>{_evidence(extras)}</details>' if extras else ''
    return f'<figure class="photo"><div class="photo-stage">{image}</div><figcaption><div class="identity">Capture {_esc(capture)}</div><p class="meta">{_esc(" · ".join(metadata))}</p>{_paragraphs(caption, "caption")}{detail}</figcaption></figure>'


def _photos(photos: list[dict], path_prefix: str = "", require_controls: bool = False) -> str:
    roles: dict[str, list[dict]] = {}
    for photo in photos:
        if not isinstance(photo, dict):
            raise ValueError("Photograph entries must be objects")
        roles.setdefault(str(photo.get("role", "photographs")), []).append(photo)
    if require_controls:
        if not any(role in roles for role in ("joint", "joint_check", "joint_discovery")):
            roles.setdefault("joint", [])
        roles.setdefault("a_only", [])
        roles.setdefault("b_only", [])
    order = [role for role in ("joint", "joint_discovery", "joint_check", "a_only", "b_only") if role in roles]
    order.extend(role for role in roles if role not in order)
    output = []
    for role in order:
        values, title = roles[role], ROLE_LABELS.get(role, _label(role))
        description = _paragraphs(ROLE_DESCRIPTIONS.get(role, ""), "small")
        content = ('<div class="photos">' + ''.join(_photo(p, path_prefix) for p in values) + '</div>' if values else
                   '<p class="empty">No photographs for this evidence group were supplied. Its absence is visible here; no substitute or supporting judgment is inferred.</p>')
        output.append(f'<section class="photo-role"><div class="role-heading"><h4>{_esc(title)}</h4><span>{len(values):,} supplied photographs</span></div>{description}{content}</section>')
    return ''.join(output) or '<p class="empty">No photographic evidence was supplied for this candidate.</p>'


def _candidate_id(candidate: dict, index: int) -> str:
    return str(candidate.get("id", candidate.get("definition_hash", f"record-{index + 1}")))


def _candidate_search(candidate: dict, index: int) -> str:
    conditions = _conditions(candidate)
    return ' '.join([_candidate_id(candidate, index), _condition_short(conditions),
                     str(candidate.get("title", "")), str(candidate.get("narrative", "")), str(candidate.get("status", "")), _reported_label(candidate), _category_code(candidate),
                     *[term for c in conditions for term in _terms(c)],
                     *[str(p.get("source", "")) for p in candidate.get("photos", [])]]).lower()


def _candidate(candidate: dict, index: int, *, path_prefix: str = "",
               index_href: str = "#candidate-index", detail_href: str | None = None) -> str:
    cid = _candidate_id(candidate, index)
    conditions = _conditions(candidate)
    status = _reported_label(candidate)
    supplied_title = candidate.get("title")
    heading = str(supplied_title) if supplied_title and str(supplied_title).strip() else f"Candidate {cid}"
    identity = f'<p class="small">Candidate {_esc(cid)}</p>' if supplied_title else ''
    evidence = []
    for field, title in [("metrics", "Measured results"), ("source_support", "Source and support"),
                         ("sensitivity", "Sensitivity"), ("controls", "Controls and counterevidence"),
                         ("control_metrics", "Control measurements")]:
        if field in candidate and not detail_href:
            evidence.append(f'<section class="evidence"><h4>{title}</h4>{_evidence(candidate[field])}</section>')
    limitation = f'<aside class="candidate-limitations"><h4>Candidate limitations</h4>{_evidence(candidate["limitations"])}</aside>' if candidate.get("limitations") else ''
    evidence_path = _local_image_path(candidate.get("evidence_path"))
    evidence_link = f'<p class="small"><a href="{_esc(path_prefix + evidence_path)}">Open the complete computed evidence record →</a></p>' if evidence_path else ''
    raw = (f'<p><a href="{_esc(detail_href)}">Full measurements, source and support checks, sensitivity and controls →</a></p>' if detail_href else
           f'<details class="candidate-raw"><summary>Complete supplied candidate record</summary><pre>{_esc(_json(candidate))}</pre></details>')
    photos = _photos(candidate.get('photos', []), path_prefix, require_controls=bool(detail_href) and len(conditions) >= 2)
    supporting = (photos + limitation if detail_href else
                  '<div class="evidence-grid">' + ''.join(evidence) + '</div>' + limitation + photos)
    return f'''<article id="candidate-{index}" class="candidate">
<div class="candidate-heading"><div><p class="eyebrow">Retained candidate · {index + 1:03d}</p><h3>{_esc(heading)}</h3>{identity}<span class="status">{_esc(status)}</span></div><a href="{_esc(index_href)}">All candidates ↑</a></div>
{_paragraphs(candidate.get('narrative', ''), 'narrative')}
{_condition_cards(conditions)}<p class="small">Terms are the supplied measured associations at each pole. They are not automatically validated landscape names.</p>
<div class="split-grid">{_split_card('Discovery', _split(candidate, 'discovery'), compact=bool(detail_href))}{_split_card('Separate check', _split(candidate, 'check'), compact=bool(detail_href))}</div>
{supporting}{evidence_link}{raw}
</article>'''


def _overview(candidates: list[dict], page_links: list[str]) -> str:
    rows = []
    for i, candidate in enumerate(candidates):
        cid = _candidate_id(candidate, i)
        discovery, check = _split(candidate, "discovery"), _split(candidate, "check")
        compact_terms = ' / '.join(' · '.join(_terms(c)[:3]) + (' …' if len(_terms(c)) > 3 else '') for c in _conditions(candidate) if _terms(c))
        term_line = f'<div class="small">{_esc(compact_terms)}</div>' if compact_terms else ''
        rows.append(f'''<tr data-candidate-index="{i}" data-search="{_esc(_candidate_search(candidate, i))}" data-status="{_esc(_category_code(candidate))}"><td><a href="{_esc(page_links[i])}">{_esc(cid)}</a></td><td class="condition-short">{_esc(_condition_short(_conditions(candidate)))}{term_line}</td><td class="metric-number">{_count(discovery.get('count', discovery.get('joint_count')))}</td><td class="metric-number">{_lift(discovery.get('lift'))}</td><td class="metric-number">{_count(check.get('count', check.get('joint_count')))}</td><td class="metric-number">{_lift(check.get('lift'))}</td><td>{_esc(_reported_label(candidate))}</td></tr>''')
    headers = ["Candidate", "Measured conjunction", "Discovery captures", "Discovery independence lift", "Check captures", "Check independence lift", "Reported category"]
    return '<p class="small">Independence lift compares the observed joint count with the expectation from separate condition frequencies within source-family, supported-view-count and retained-support strata. The Gaussian-copula correlation comparison is reported separately.</p><div class="table-wrap"><table class="overview-table"><thead><tr>' + ''.join(f'<th scope="col">{_esc(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _head(title: str, asset_path: str) -> str:
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light"><title>{_esc(title)} · Landscape Signatures</title><link rel="stylesheet" href="{_esc(asset_path)}/report.css"><script defer src="{_esc(asset_path)}/report.js"></script></head>'''


def _detail_page(candidate: dict, index: int, total: int, *, index_file: str,
                 assets: str, json_path: str) -> str:
    cid = _candidate_id(candidate, index)
    nav = [f'<a href="../{_esc(index_file)}#candidate-index">All {total:,} candidates</a>']
    if index > 0:
        nav.append(f'<a href="candidate-{index - 1:05d}.html">← Previous candidate</a>')
    if index + 1 < total:
        nav.append(f'<a href="candidate-{index + 1:05d}.html">Next candidate →</a>')
    return (_head(f"Candidate {cid}", "../" + assets) +
            '<body><a class="skip" href="#candidate-' + str(index) + '">Skip to candidate evidence</a>' +
            f'<header class="masthead"><div class="brand"><b aria-hidden="true">LS</b><div><strong>Landscape Signatures</strong><small>National structure synthesis · candidate {index + 1:,} of {total:,}</small></div></div><div><a href="../{_esc(index_file)}">Report findings ↗</a></div></header>' +
            '<main class="layout"><nav class="nav" aria-label="Candidate pages">' + ''.join(nav) + '</nav>' +
            _candidate(candidate, index, path_prefix="../", index_href="../" + index_file + "#candidate-index") +
            f'<p class="small">The shared methods, limitations and source bindings are recorded once in the <a href="../{_esc(index_file)}#provenance">report provenance</a>. The <a href="../{_esc(json_path)}">complete report JSON</a> retains all supplied fields.</p></main>' +
            '<footer class="footer">Swiss Landscape Signatures · Recurring capture-profile patterns are not by themselves confirmed landscape signatures.</footer></body></html>')


def render_report(report: dict, output: Path) -> Path:
    """Write a static report bundle, preserving every supplied candidate.

    output names the index HTML. Sibling <stem>_candidates/ and <stem>_assets/
    directories contain every detail page and shared CSS/JS. A <stem>.report.json
    sidecar stores the full input once; pages do not repeat global provenance.
    Photos and evidence_path are relative to output.parent and are rebased for
    detail pages. No input images, analyses or report definitions are modified.
    """
    if not isinstance(report, dict):
        raise TypeError("report must be a JSON object")
    candidates = report.get("candidates", [])
    if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
        raise ValueError("report.candidates must be a list of objects")
    raw = _json(report)
    summary = report.get("summary", {})
    if isinstance(summary, str):
        summary = {"narrative": summary}
    if not isinstance(summary, dict):
        raise ValueError("report.summary must be an object or string")
    identities = [_candidate_id(candidate, i) for i, candidate in enumerate(candidates)]
    if len(identities) != len(set(identities)):
        raise ValueError("Candidate IDs must be unique for overview selection and page navigation")
    by_id = {cid: i for i, cid in enumerate(identities)}
    overview_ids = report.get("overview_candidate_ids", [])
    if not isinstance(overview_ids, list):
        raise ValueError("overview_candidate_ids must be a list")
    overview_ids = list(dict.fromkeys(str(cid) for cid in overview_ids))
    unknown = [cid for cid in overview_ids if cid not in by_id]
    if unknown:
        raise ValueError(f"Unknown overview candidate IDs: {unknown}")
    for candidate in candidates:
        _conditions(candidate)
        if not isinstance(candidate.get("photos", []), list):
            raise ValueError("Candidate photos must be a list")
    output = Path(output)
    assets_name, pages_name = output.stem + "_assets", output.stem + "_candidates"
    json_name = output.stem + ".report.json"
    assets_url, pages_url = quote(assets_name, safe="._-~"), quote(pages_name, safe="._-~")
    index_url, json_url = quote(output.name, safe="._-~"), quote(json_name, safe="._-~")
    page_links = [f"{pages_url}/candidate-{i:05d}.html" for i in range(len(candidates))]
    title = report.get("title") or summary.get("title") or "National visual structure"
    headline = summary.get("headline", "")
    narrative = summary.get("narrative", summary.get("text", ""))
    scope = summary.get("scope", "")
    findings = report.get("findings", [])
    statistics = summary.get("statistics", {})
    stats = ''.join(f'<div class="stat"><strong>{_esc(_display(v))}</strong><span>{_esc(_label(k))}</span></div>' for k, v in statistics.items()) if isinstance(statistics, dict) else ''
    categories = {_category_code(c): _reported_label(c) for c in candidates}
    options = '<option value="">All reported categories</option>' + ''.join(f'<option value="{_esc(code)}">{_esc(label)}</option>' for code, label in categories.items())
    failures = f'<section id="failures" class="section"><h2>Failures and counterevidence</h2><div class="failure-list">{_findings(report["failures"])}</div></section>' if report.get("failures") else ''
    limitations = _evidence(report.get("limitations", [])) if report.get("limitations") else '<p>No limitations were supplied. Absence of this text is not evidence that the analysis has no limitations.</p>'
    methods = f'<section class="section"><h2>Analysis and controls</h2>{_evidence(report["methods"])}</section>' if report.get("methods") else ''
    illustrated = ''
    if overview_ids:
        cards = ''.join(_candidate(candidates[by_id[cid]], by_id[cid], detail_href=page_links[by_id[cid]]) for cid in overview_ids)
        illustrated = f'<section id="illustrated-findings" class="section"><div class="section-heading"><h2>Illustrated findings</h2><p>{len(overview_ids):,} candidates selected for illustration by the supplied analysis. The full inventory below retains all {len(candidates):,} candidates.</p></div>{cards}</section>'
    candidate_section = f'''<section id="candidate-index" class="section"><div class="section-heading"><h2>All retained candidates</h2><p>{len(candidates):,} candidate records, preserved in the supplied order. Each links to its full detail page. Illustration selection does not change eligibility.</p></div>
<div class="filterbar js-only"><label for="candidate-search">Find a direction, measured phrase, source or candidate<input id="candidate-search" type="search" placeholder="Search this completed report…" autocomplete="off"></label><label for="candidate-status">Reported category<select id="candidate-status">{options}</select></label><button id="reset-filter" type="button">Show all candidates</button></div>
<p id="candidate-count" class="filter-count" aria-live="polite">{len(candidates):,} of {len(candidates):,} retained candidates shown. No candidate is hidden by default.</p>
{_overview(candidates, page_links)}<p id="no-filter-matches" class="empty" hidden>No candidate matches these display filters. Choose “Show all candidates” to restore the complete inventory.</p>
{'' if candidates else '<p class="empty">No candidates were retained in the supplied report. Read the findings, failures and selection rules to interpret that outcome.</p>'}</section>'''
    generated = _esc(report.get("generated_at", "Date not supplied"))
    report_status = _esc(_label(report.get("status", "Analytical status is recorded in the evidence below")))
    additional = (f'<section id="additional-findings" class="section"><h2>What this adds beyond individual directions</h2><div class="finding-grid">{_findings(report["additional_to_individual_axes"])}</div></section>'
                  if report.get("additional_to_individual_axes") else '')
    page = _head(str(title), assets_url) + f'''
<body><a class="skip" href="#findings">Skip to findings</a><header class="masthead"><div class="brand"><b aria-hidden="true">LS</b><div><strong>Landscape Signatures</strong><small>National model · completed analytical report</small></div></div><div>{generated}<br>{report_status}</div></header>
<main class="layout"><header class="hero"><p class="eyebrow">Automated analysis and synthesis</p><h1>{_esc(title)}</h1>{_paragraphs(headline, 'lede')}{_paragraphs(narrative)}{_paragraphs(scope, 'scope')}</header>
<nav class="nav" aria-label="Report contents"><a href="#findings">Findings</a>{'<a href="#illustrated-findings">Illustrated findings</a>' if illustrated else ''}<a href="#candidate-index">All candidates ({len(candidates):,})</a>{'<a href="#failures">Failures</a>' if failures else ''}<a href="#limitations">Scope and limitations</a><a href="#provenance">Provenance</a><button class="print js-only" id="print-report" type="button">Print report</button></nav>
{'<div class="stat-grid">' + stats + '</div>' if stats else ''}
<section id="findings" class="section"><h2>What the analysis found</h2><div class="finding-grid">{_findings(findings)}</div></section>{additional}{failures}{methods}{illustrated}{candidate_section}
<section id="limitations" class="section limitations"><h2>Scope and limitations</h2>{limitations}</section>
<section id="provenance" class="section"><h2>Evidence and provenance</h2><p class="small">Every computed candidate and photograph record is retained in the linked detail pages. A recurring capture-profile pattern is not by itself a confirmed landscape signature.</p><details><summary>Source identities, method bindings and verification receipts</summary>{_evidence(report.get('provenance', {}))}</details>
<div class="machine-data"><p><a href="{_esc(json_url)}">Complete machine-readable report JSON →</a></p><p class="small">The JSON sidecar retains the full input, including fields not shown in the overview. Save the index together with its candidate pages, shared assets, JSON and relative photograph files.</p></div></section>
</main><footer class="footer">Swiss Landscape Signatures · National representation · Evidence before interpretation</footer></body></html>
'''
    _write(output.parent / assets_name / "report.css", CSS)
    _write(output.parent / assets_name / "report.js", JS)
    _write(output.parent / json_name, raw + "\n")
    for i, candidate in enumerate(candidates):
        _write(output.parent / pages_name / f"candidate-{i:05d}.html",
               _detail_page(candidate, i, len(candidates), index_file=index_url,
                            assets=assets_url, json_path=json_url))
    # Publish the index last, after every linked page and shared asset exists.
    _write(output, page)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", nargs="?", type=Path, help="Completed analysis JSON")
    parser.add_argument("--output", type=Path, help="HTML output; defaults to index.html beside the JSON")
    parser.add_argument("--sample", type=Path, help="Write the illustrative schema sample, without running an analysis")
    args = parser.parse_args()
    if args.sample:
        args.sample.parent.mkdir(parents=True, exist_ok=True)
        args.sample.write_text(_json(SAMPLE_REPORT) + "\n", encoding="utf-8")
        print(args.sample)
        return
    if args.report is None:
        parser.error("Provide report.json or --sample PATH")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(render_report(report, args.output or args.report.parent / "index.html"))


if __name__ == "__main__":
    main()
