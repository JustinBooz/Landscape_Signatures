#!/usr/bin/env python3
"""Build the internal visual explainer for the current v2 masked atom workflow.

The 20 photographs are selected from the prospective, source-balanced mask panel.
The selection is deliberately chosen to show both high and low retained support;
it is an illustration, not a prevalence estimate. Images are decoded from the
canonical archive member resolved by corpus_tars.py and joined by global_index.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import sys
import tarfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ASSETS = OUT / "assets"
MASK = ROOT / "graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925"
PANEL = MASK / "validation"
sys.path.insert(0, str(ROOT / "graph_pipeline"))
from corpus_tars import open_tar, member_name, resolve  # noqa: E402


SOURCES = [
    "apple", "google", "flickr", "commons", "mapillary_sequence",
    "mapillary_pano", "mapillary_pano_ch",
]
EXTRA_SOURCES = [
    "mapillary_sequence", "mapillary_pano", "mapillary_pano_ch",
    "apple", "google", "flickr",
]


def stable_key(uid: str) -> str:
    return hashlib.sha256(("v2-visual-explainer-20260925:" + uid).encode()).hexdigest()


def mask_cells(arrays, row: int) -> list[str]:
    names = [(name, arrays[name][row]) for name in
             ("primary_bits", "confound_bits", "uncertain_bits", "invalid_bits")]
    out = []
    for cell in range(64):
        bit = 1 << cell
        if int(names[0][1]) & bit:
            out.append("E")
        elif int(names[1][1]) & bit:
            out.append("C")
        elif int(names[2][1]) & bit:
            out.append("U")
        elif int(names[3][1]) & bit:
            out.append("X")
        else:
            out.append("X")
    return out


def select_twenty(panel: pd.DataFrame, photos: pd.DataFrame, arrays) -> list[dict]:
    panel = panel.merge(photos[["global_index", "n_E", "n_C", "n_U", "whole_view", "reason"]],
                        on="global_index", how="left", validate="one_to_one")
    panel["n_E"] = panel.global_index.map(lambda i: int(arrays["retained_regions"][i]))
    panel["n_C"] = panel.global_index.map(lambda i: int(sum((int(arrays["confound_bits"][i]) >> c) & 1
                                                            for c in range(64))))
    panel["n_U"] = panel.global_index.map(lambda i: int(sum((int(arrays["uncertain_bits"][i]) >> c) & 1
                                                            for c in range(64))))

    chosen: list[pd.Series] = []
    used: set[int] = set()
    for source in SOURCES:
        group = panel[panel.source == source].copy()
        # Do not pair an image with a mask/token row when the available archive
        # is only an approved equivalent, not the byte-identical embedding input.
        group = group[group.embedding_file.map(lambda f: resolve(f)[1] == "identical")]
        if len(group) < 2:
            raise RuntimeError(f"prospective panel lacks two identity-matched rows for source={source}")
        group["_tie"] = group.image_uid.map(stable_key)
        low = group.sort_values(["n_E", "_tie"]).iloc[0]
        high = group.sort_values(["n_E", "_tie"], ascending=[False, True]).iloc[0]
        chosen.extend([low, high])
        used.update([int(low.global_index), int(high.global_index)])

    for source in EXTRA_SOURCES:
        group = panel[(panel.source == source) & (~panel.global_index.isin(used))].copy()
        group = group[group.embedding_file.map(lambda f: resolve(f)[1] == "identical")]
        if group.empty:
            continue
        group["_impact"] = group.n_C + group.n_U
        group["_tie"] = group.image_uid.map(stable_key)
        row = group.sort_values(["_impact", "_tie"], ascending=[False, True]).iloc[0]
        chosen.append(row)
        used.add(int(row.global_index))

    if len(chosen) != 20:
        raise RuntimeError(f"selection must contain 20 photos; got {len(chosen)}")
    result = []
    extras = Counter()
    source_counts = Counter()
    for r in chosen:
        gi = int(r.global_index)
        cells = mask_cells(arrays, gi)
        e, c, u, x = (cells.count(k) for k in ("E", "C", "U", "X"))
        source_counts[str(r.source)] += 1
        is_extra = source_counts[str(r.source)] > 2
        if is_extra:
            extras[str(r.source)] += 1
        role = "extra confound/uncertain example" if is_extra else (
            "lower retained-support example" if e <= min(
                int(arrays["retained_regions"][int(q.global_index)])
                for q in panel[panel.source == r.source].itertuples()) else
            "higher retained-support example")
        result.append({
            "global_index": gi,
            "image_uid": str(r.image_uid),
            "source": str(r.source),
            "embedding_file": str(r.embedding_file),
            "sample_key": str(r.sample_key),
            "image_type": str(r.image_type),
            "mask_cells": cells,
            "n_E": e, "n_C": c, "n_U": u, "n_invalid": x,
            "role": role,
            "whole_view": None if pd.isna(r.whole_view) else str(r.whole_view),
            "review_reason": None if pd.isna(r.reason) else str(r.reason),
        })
    return result


def crop_518(raw: bytes) -> Image.Image:
    """Mirror the registered stream framing: resize short side to 518, center crop."""
    im = Image.open(BytesIO(raw)).convert("RGB")
    w, h = im.size
    scale = 518 / min(w, h)
    size = (max(round(w * scale), 518), max(round(h * scale), 518))
    im = im.resize(size, Image.Resampling.BICUBIC)
    left, top = (im.width - 518) // 2, (im.height - 518) // 2
    return im.crop((left, top, left + 518, top + 518))


def render_svg(item: dict) -> str:
    fills = {"E": "#1c765e", "C": "#d54f43", "U": "#e0a437", "X": "#68736e"}
    parts = ['<svg class="mask-grid" viewBox="0 0 518 518" aria-label="8 by 8 exterior mask">']
    for n, state in enumerate(item["mask_cells"]):
        row, col = divmod(n, 8)
        x, y = col * 64.75, row * 64.75
        if state == "E":
            fill = "rgba(28,118,94,.035)"
            opacity = "1"
        else:
            fill = {"C": "rgba(213,79,67,.64)", "U": "rgba(224,164,55,.57)",
                    "X": "rgba(43,51,48,.73)"}[state]
            opacity = ".95"
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="64.75" height="64.75" '
                     f'fill="{fill}" stroke="rgba(255,255,255,.75)" stroke-width="1.1" '
                     f'data-state="{state}" opacity="{opacity}"><title>row {row+1}, column {col+1}: '
                     f'{html.escape(state)}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def card(item: dict, number: int) -> str:
    e, c, u, x = item["n_E"], item["n_C"], item["n_U"], item["n_invalid"]
    eligible = e >= 8
    status = "eligible token field" if eligible else "below 8-cell support floor"
    return f"""<article class="photo-card">
      <div class="photo-wrap"><img src="assets/{item['asset']}" alt="Source photograph {number} from {html.escape(item['source'])}">
        {render_svg(item)}</div>
      <div class="photo-meta"><span class="num">{number:02d}</span><span class="source">{html.escape(item['source'].replace('_',' '))}</span>
        <span class="status {'admit' if eligible else 'reject'}">{status}</span></div>
      <div class="counts"><b>{e}/64</b> E cells retained <i>·</i> {c} confound <i>·</i> {u} uncertain <i>·</i> {x} invalid</div>
      <p class="role">{html.escape(item['role'])}</p>
      <div class="token-note">{(f'{e} retained region tokens · each holds ≤64 active region atoms; one separate whole-image scene code.' if eligible else 'Image kept for audit; no primary region-token geometry. Scene code remains a separate whole-image view.')}</div>
    </article>"""


def svg_pipeline() -> str:
    return r'''<svg viewBox="0 0 1180 470" role="img" aria-label="Two parallel image representation pathways">
      <defs><marker id="arrow1" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#66746d"/></marker></defs>
      <rect x="22" y="26" width="178" height="82" rx="14" class="node input"/><text x="111" y="59" class="title" text-anchor="middle">Photograph</text><text x="111" y="83" class="small" text-anchor="middle">518 px center crop</text>
      <path d="M201 67H264" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="272" y="22" width="250" height="91" rx="14" class="node model"/><text x="397" y="54" class="title" text-anchor="middle">ViT-L / 16, DINO.txt aligned</text><text x="397" y="79" class="small" text-anchor="middle">528 px input → 33 × 33 patch tokens</text><text x="397" y="98" class="micro" text-anchor="middle">1,089 × 1,024-d token vectors</text>
      <path d="M523 67H583" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="590" y="22" width="235" height="91" rx="14" class="node region"/><text x="707" y="54" class="title" text-anchor="middle">Fractional-area pooling</text><text x="707" y="79" class="small" text-anchor="middle">33 × 33 → 8 × 8 field</text><text x="707" y="98" class="micro" text-anchor="middle">64 tokens · 1,024 dimensions each</text>
      <path d="M826 67H882" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="889" y="22" width="265" height="91" rx="14" class="node region"/><text x="1021" y="54" class="title" text-anchor="middle">Region SAE dictionary</text><text x="1021" y="79" class="small" text-anchor="middle">32,768 atoms · TopK 64</text><text x="1021" y="98" class="micro" text-anchor="middle">sparse atom code stays at each cell</text>
      <rect x="590" y="149" width="564" height="84" rx="14" class="node mask"/><text x="872" y="181" class="title" text-anchor="middle">Exterior-part mask on the region tokens</text><text x="872" y="207" class="small" text-anchor="middle">E retained · C removed · U unresolved · invalid tracked separately</text>
      <path d="M1021 114V143" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="590" y="270" width="564" height="82" rx="14" class="node geometry"/><text x="872" y="301" class="title" text-anchor="middle">Clean-exterior token field</text><text x="872" y="326" class="small" text-anchor="middle">sparse atom activations + original row / column + observed support</text>
      <path d="M872 234V263" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="22" y="149" width="220" height="82" rx="14" class="node scene"/><text x="132" y="180" class="title" text-anchor="middle">DINOv3-7B</text><text x="132" y="205" class="small" text-anchor="middle">global CLS vector · 4,096-d</text>
      <path d="M111 109V140" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="22" y="270" width="220" height="82" rx="14" class="node scene"/><text x="132" y="301" class="title" text-anchor="middle">Scene SAE dictionary</text><text x="132" y="326" class="small" text-anchor="middle">32,768 atoms · TopK 64</text>
      <path d="M132 232V261" class="arrow" marker-end="url(#arrow1)"/>
      <path d="M243 311C379 311 420 311 582 311" class="arrow dotted" marker-end="url(#arrow1)"/>
      <text x="405" y="295" class="micro" text-anchor="middle">linked by image co-firing</text>
      <rect x="22" y="386" width="1132" height="57" rx="13" class="note"/><text x="588" y="411" class="small" text-anchor="middle">Two different dictionaries and scales. A scene atom is not a region atom; co-firing is a statistical link, not a semantic identity.</text><text x="588" y="431" class="micro" text-anchor="middle">The 20 photographs below illustrate the inputs and masks; dictionary fitting uses the registered corpus fit samples, not these 20.</text>
    </svg>'''


def svg_sae() -> str:
    return r'''<svg viewBox="0 0 1180 390" role="img" aria-label="Sparse autoencoder dictionary training and scoring">
      <defs><marker id="arrow2" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#66746d"/></marker></defs>
      <text x="35" y="39" class="kicker">REGION SAE · TRAIN ON PATCH-ALIGNED REGION TOKENS</text>
      <rect x="30" y="66" width="174" height="90" rx="13" class="node input"/><text x="117" y="101" class="title" text-anchor="middle">x: 1,024-d</text><text x="117" y="126" class="small" text-anchor="middle">one 8×8 cell token</text>
      <path d="M205 111H270" class="arrow" marker-end="url(#arrow2)"/>
      <rect x="278" y="66" width="195" height="90" rx="13" class="node model"/><text x="375" y="101" class="title" text-anchor="middle">Encoder</text><text x="375" y="126" class="small" text-anchor="middle">learned 32,768 scores</text>
      <path d="M474 111H538" class="arrow" marker-end="url(#arrow2)"/>
      <rect x="546" y="66" width="215" height="90" rx="13" class="node region"/><text x="653" y="101" class="title" text-anchor="middle">TopK = 64</text><text x="653" y="126" class="small" text-anchor="middle">sparse atom activations</text>
      <path d="M762 111H827" class="arrow" marker-end="url(#arrow2)"/>
      <rect x="835" y="66" width="178" height="90" rx="13" class="node model"/><text x="924" y="101" class="title" text-anchor="middle">Decoder</text><text x="924" y="126" class="small" text-anchor="middle">reconstruct x̂</text>
      <path d="M1014 111H1082" class="arrow" marker-end="url(#arrow2)"/>
      <rect x="1090" y="66" width="68" height="90" rx="13" class="node input"/><text x="1124" y="101" class="title" text-anchor="middle">x̂</text><text x="1124" y="126" class="micro" text-anchor="middle">loss</text>
      <path d="M1124 159V208H117V159" class="arrow loop" marker-end="url(#arrow2)"/><text x="615" y="200" class="small" text-anchor="middle">update encoder and dictionary to reduce reconstruction error; AuxK revives dead dictionary entries</text>
      <rect x="30" y="239" width="530" height="118" rx="13" class="node note"/><text x="54" y="270" class="title">Fit the dictionary</text><text x="54" y="296" class="small">200,000 frame fit sample × 64 cells = 12.8M ViT-L tokens</text><text x="54" y="320" class="small">sample stratified by capture source × 5 km block</text><text x="54" y="342" class="micro">The 20 shown photos are examples, not the SAE training set.</text>
      <rect x="582" y="239" width="576" height="118" rx="13" class="node geometry"/><text x="606" y="270" class="title">Freeze, then score every corpus token</text><text x="606" y="296" class="small">Fit sample discovers the basis; corpus-wide inference produces sparse codes.</text><text x="606" y="320" class="small">The mask selects which cell codes enter exterior geometry.</text><text x="606" y="342" class="micro">Separate 7B scene SAE: 4,096-d CLS → its own 32,768-atom / TopK-64 dictionary.</text>
    </svg>'''


def svg_mask() -> str:
    cells = []
    for n in range(64):
        row, col = divmod(n, 8)
        x, y = 41 + col * 26, 89 + row * 26
        state = "E" if (row + col) % 7 in (0, 1, 2, 4) else ("C" if n in (2, 3, 10, 11, 18) else "U")
        fill = {"E": "#4a9579", "C": "#d85f51", "U": "#e0ae4f"}[state]
        cells.append(f'<rect x="{x}" y="{y}" width="24" height="24" rx="3" fill="{fill}"/>')
    return r'''<svg viewBox="0 0 1180 350" role="img" aria-label="Mask cell decisions preserve the 8 by 8 token positions">
      <text x="36" y="39" class="kicker">CELL-LEVEL CONTROL · NOT PIXEL SEGMENTATION, NOT AN IMAGE-WIDE LANDSCAPE LABEL</text>
      <rect x="24" y="61" width="278" height="258" rx="15" class="node input"/>''' + "".join(cells) + r'''<text x="171" y="307" class="micro" text-anchor="middle">same 8 × 8 cell addresses remain fixed</text>
      <rect x="338" y="70" width="238" height="67" rx="12" class="node region"/><text x="457" y="98" class="title" text-anchor="middle">E · retained</text><text x="457" y="120" class="small" text-anchor="middle">exterior mass ≥ ⅔; confound ≤ 0.10</text>
      <rect x="338" y="153" width="238" height="67" rx="12" class="node confound"/><text x="457" y="181" class="title" text-anchor="middle">C · removed</text><text x="457" y="203" class="small" text-anchor="middle">confound mass ≥ 0.20; exterior &lt; ⅔</text>
      <rect x="338" y="236" width="238" height="67" rx="12" class="node uncertain"/><text x="457" y="264" class="title" text-anchor="middle">U / invalid · unresolved</text><text x="457" y="286" class="small" text-anchor="middle">tracked; not treated as a zero-valued token</text>
      <path d="M582 185H631" class="arrow" marker-end="url(#arrow1)"/>
      <rect x="641" y="78" width="505" height="91" rx="14" class="node geometry"/><text x="893" y="112" class="title" text-anchor="middle">Only E tokens feed the primary geometry</text><text x="893" y="139" class="small" text-anchor="middle">retain sparse code + original (row, column) location</text><text x="893" y="158" class="micro" text-anchor="middle">minimum image support: 8 E cells</text>
      <rect x="641" y="192" width="505" height="111" rx="14" class="node note"/><text x="666" y="222" class="title">What the mask means</text><text x="666" y="249" class="small">A pragmatic atom-mass dominance rule that reduces known confounds.</text><text x="666" y="273" class="small">Outdoor buildings, roads, farms, water and vegetation remain eligible.</text><text x="666" y="294" class="micro">It is imperfect; cell admission does not certify the whole photograph.</text>
    </svg>'''


def svg_geometry() -> str:
    # Exact spectrum values reported in the 2026-09-25 campaign ledger.
    pts = [(22, 50), (166, 75), (1004, 90), (1916, 95), (4004, 99)]
    x0, y0, x1, y1 = 77, 276, 567, 110
    path = " ".join(("M" if i == 0 else "L") +
                    f"{x0+(x1-x0)*rank/4004:.1f},{y0-(y0-y1)*pct/100:.1f}"
                    for i, (rank, pct) in enumerate(pts))
    marks = "".join(f'<circle cx="{x0+(x1-x0)*rank/4004:.1f}" cy="{y0-(y0-y1)*pct/100:.1f}" r="5" fill="#14775c"/><text x="{x0+(x1-x0)*rank/4004:.1f}" y="{y0-(y0-y1)*pct/100-11:.1f}" class="chart-label" text-anchor="middle">{rank:,} · {pct}%</text>' for rank, pct in pts)
    return f'''<svg viewBox="0 0 1180 430" role="img" aria-label="Direct token geometry, clusters and exact variance spectrum">
      <defs><marker id="arrow3" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#66746d"/></marker></defs>
      <text x="34" y="38" class="kicker">FULL RETAINED REGION-TOKEN FIELD · POSITION AND OBSERVED SUPPORT STAY EXPLICIT</text>
      <rect x="28" y="64" width="276" height="108" rx="14" class="node geometry"/><text x="166" y="97" class="title" text-anchor="middle">Per-image token set</text><text x="166" y="124" class="small" text-anchor="middle">sparse 32,768-atom codes</text><text x="166" y="148" class="small" text-anchor="middle">+ 8 × 8 cell locations + E mask</text>
      <path d="M306 118H363" class="arrow" marker-end="url(#arrow3)"/>
      <rect x="372" y="64" width="311" height="108" rx="14" class="node region"/><text x="527" y="97" class="title" text-anchor="middle">Token-field similarity</text><text x="527" y="124" class="small" text-anchor="middle">cos(atom code) × Gaussian(position)</text><text x="527" y="148" class="small" text-anchor="middle">normalize on observed token support</text>
      <path d="M685 118H742" class="arrow" marker-end="url(#arrow3)"/>
      <rect x="751" y="64" width="394" height="108" rx="14" class="node model"/><text x="948" y="97" class="title" text-anchor="middle">Shortlist, exact rerank, sparse graph</text><text x="948" y="124" class="small" text-anchor="middle">sketch proposes; original sparse tokens decide</text><text x="948" y="148" class="micro" text-anchor="middle">low support / overlap widens uncertainty</text>
      <path d="M948 173V207" class="arrow" marker-end="url(#arrow3)"/>
      <rect x="751" y="215" width="394" height="81" rx="14" class="node scene"/><text x="948" y="246" class="title" text-anchor="middle">Partition and map</text><text x="948" y="273" class="small" text-anchor="middle">co-equal methods; place coherence is checked after</text>
      <path d="M751 255H699" class="arrow dotted" marker-end="url(#arrow3)"/><text x="726" y="238" class="micro" text-anchor="middle">characterize</text>
      <rect x="365" y="215" width="326" height="81" rx="14" class="node note"/><text x="528" y="246" class="title" text-anchor="middle">Axes + regional descriptions</text><text x="528" y="273" class="small" text-anchor="middle">stability · poles · residual axes · captions</text>
      <rect x="28" y="204" width="276" height="118" rx="14" class="node chart"/><text x="166" y="229" class="title" text-anchor="middle">Exact centered spectrum</text><path d="M{x0} {y0}H{x1}" class="axisline"/><path d="M{x0} {y0}V{y1}" class="axisline"/><path d="{path}" class="curve"/>{marks}<text x="318" y="286" class="micro">Axes required for variance coverage</text>
      <text x="36" y="347" class="small">50 / 75 / 90 / 95 / 99% need 22 / 166 / 1,004 / 1,916 / 4,004 directions across 848.2M retained tokens.</text>
      <text x="36" y="371" class="micro">This is a measured variance spectrum, not a chosen count of stable or interpretable axes.</text>
      <rect x="28" y="389" width="1117" height="25" rx="8" class="statusbar"/><text x="586" y="407" class="status-text" text-anchor="middle">Status in the 15:20 campaign record: exact spectrum complete; split stability, photographic names, direct graph and regionalization still in progress.</text>
    </svg>'''


CSS = r'''
:root{--ink:#20322d;--muted:#65756e;--paper:#f3f1e9;--card:#fffef9;--line:#d9dfd7;--green:#23755d;--amber:#d29a35;--red:#c55143;--soft:#e9eee7}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;line-height:1.46}
.page{max-width:1340px;margin:auto;padding:36px 42px 70px}.hero{padding:28px 32px 31px;border-radius:22px;background:#1f332e;color:#f8f7f0;position:relative;overflow:hidden}.hero:after{content:"";position:absolute;right:-65px;top:-105px;width:370px;height:370px;border:1px solid #779282;border-radius:50%;box-shadow:0 0 0 34px #ffffff07,0 0 0 68px #ffffff05}.eyebrow,.kicker{font-size:11px;letter-spacing:.14em;text-transform:uppercase;font-weight:750;color:#83b59e}.hero h1{font-size:38px;line-height:1.08;letter-spacing:-.035em;max-width:760px;margin:14px 0}.hero p{max-width:800px;color:#d0ded5;font-size:16px;margin:0}.stamp{margin-top:22px;display:inline-flex;align-items:center;gap:9px;color:#f8efda;background:#654e25;border:1px solid #927341;padding:7px 11px;border-radius:99px;font-size:12px;font-weight:700}.stamp:before{content:"";width:8px;height:8px;border-radius:50%;background:#e6ae43;box-shadow:0 0 0 3px #e6ae4329}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0 38px}.stat{border:1px solid var(--line);background:var(--card);padding:14px 16px;border-radius:14px}.stat strong{display:block;font-size:21px;letter-spacing:-.03em}.stat span{color:var(--muted);font-size:12px}
section{margin:40px 0 52px}.section-head{display:flex;gap:24px;align-items:end;justify-content:space-between;margin-bottom:18px}.section-head h2{font-size:25px;line-height:1.1;letter-spacing:-.025em;margin:6px 0}.section-head p{margin:0;max-width:580px;color:var(--muted);font-size:14px}.section-num{color:var(--green);font-size:11px;font-weight:800;letter-spacing:.14em;text-transform:uppercase}.figure{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 18px 14px;box-shadow:0 3px 10px #18221d08}.figure svg{display:block;width:100%;height:auto;overflow:visible}.node{stroke:#d8dfd8;stroke-width:1.2}.input{fill:#f2f0e8}.model{fill:#e8edf0}.region{fill:#e5f0e9}.mask{fill:#f3e8ca}.geometry{fill:#e5eee9}.scene{fill:#e9e9f0}.confound{fill:#f7e8e4}.uncertain{fill:#f5efd9}.note{fill:#f8f7f0;stroke:#e2e0d4}.title{font-size:16px;font-weight:750;fill:#23362f}.small{font-size:12.4px;fill:#53635c}.micro{font-size:10.3px;fill:#65756e}.kicker{font-size:10.5px;fill:#537867}.arrow{stroke:#68766f;stroke-width:2;fill:none}.dotted{stroke-dasharray:5 5}.loop{stroke:#7b8b81;stroke-width:1.4;stroke-dasharray:5 4}.chart{fill:#f8faf6;stroke:#d8dfd8}.axisline{stroke:#aebbb2;stroke-width:1}.curve{fill:none;stroke:#19775e;stroke-width:3}.chart-label{font-size:10px;fill:#44574d;font-weight:700}.statusbar{fill:#f0e9d8;stroke:#ddcfad}.status-text{font-size:10px;fill:#69531f;font-weight:700}
.callout{border-left:4px solid var(--amber);padding:12px 16px;background:#faf4e5;border-radius:0 11px 11px 0;color:#5d523a;font-size:13px;margin:14px 0 0}.inline-note{color:var(--muted);font-size:12px;margin:12px 2px 0}.photo-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.photo-card{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 2px 7px #1c2c2607}.photo-wrap{position:relative;aspect-ratio:1/1;background:#d9ded9}.photo-wrap img{width:100%;height:100%;object-fit:cover;display:block}.mask-grid{position:absolute;inset:0;width:100%;height:100%}.photo-meta{display:flex;align-items:center;gap:7px;padding:10px 11px 2px}.num{font-size:11px;color:var(--green);font-weight:800}.source{text-transform:capitalize;font-size:12px;font-weight:760;flex:1}.status{font-size:9px;padding:3px 6px;border-radius:20px;font-weight:700;white-space:nowrap}.admit{color:#22664f;background:#e5f0e9}.reject{color:#8b3f35;background:#f6e7e3}.counts{padding:4px 11px;font-size:10.5px;color:#526159}.counts b{color:#1e6c54;font-size:12px}.counts i{font-style:normal;color:#a5aea7;padding:0 2px}.role{margin:5px 11px 4px;color:#79847e;font-size:10px;text-transform:uppercase;letter-spacing:.04em}.token-note{margin:0 11px 11px;padding-top:7px;border-top:1px solid #edf0eb;color:#53635b;font-size:10px}.key{display:flex;flex-wrap:wrap;gap:13px;margin:14px 2px 2px;color:#57655e;font-size:11px}.key span{display:inline-flex;align-items:center;gap:6px}.swatch{width:12px;height:12px;border-radius:3px;display:inline-block}.swatch.e{background:#4a9579}.swatch.c{background:#d85f51}.swatch.u{background:#e0ae4f}.swatch.x{background:#68736e}
.status-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.status-card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:15px}.status-card h3{font-size:14px;margin:7px 0}.status-card p{font-size:12px;color:var(--muted);margin:0}.pill{display:inline-block;text-transform:uppercase;font-size:9px;letter-spacing:.1em;font-weight:800;border-radius:20px;padding:4px 7px;background:#e9eee9;color:#426756}.pill.run{background:#f4ecd8;color:#80611e}.footer{border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:11px}.footer a{color:var(--green)}
@media(max-width:900px){.page{padding:20px}.photo-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.stats{grid-template-columns:repeat(2,1fr)}.section-head{display:block}.section-head p{margin-top:8px}.hero h1{font-size:32px}}
@media(max-width:620px){.photo-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.status-grid{grid-template-columns:1fr}.page{padding:12px}.hero{padding:23px 20px}.stats{gap:8px}.figure{padding:8px}.photo-meta{flex-wrap:wrap}.status{font-size:8px}}
@media print{body{background:white}.page{max-width:none;padding:10mm}.hero{print-color-adjust:exact}.photo-card,.figure,.stat,.status-card{break-inside:avoid;box-shadow:none}.photo-grid{grid-template-columns:repeat(4,1fr)}section{break-before:page}.hero+section{break-before:auto}.photo-wrap{print-color-adjust:exact}.figure{print-color-adjust:exact}}
'''


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL / "selected.parquet")
    photo_labels = pd.read_parquet(PANEL / "cell_labels/photos.parquet")
    arrays = {name: np.load(MASK / f"{name}.npy", mmap_mode="r") for name in
              ("primary_bits", "confound_bits", "uncertain_bits", "invalid_bits", "retained_regions")}
    items = select_twenty(panel, photo_labels, arrays)

    # Each selected row is decoded through the audit's canonical tar resolver.
    # No UID-only image lookup or first-match tar search is allowed here.
    for i, item in enumerate(items, 1):
        row = type("Row", (), {"sample_key": item["sample_key"], "image_type": item["image_type"]})()
        tar, tar_path, identity = open_tar(embedding_file=item["embedding_file"])
        try:
            name = member_name(row)
            ext = tar.extractfile(name)
            if ext is None:
                raise FileNotFoundError(f"canonical tar has no expected member {name}")
            raw = ext.read()
        finally:
            tar.close()
        item["canonical_tar"] = tar_path
        item["tar_identity"] = identity
        item["archive_member"] = name
        item["member_sha256"] = hashlib.sha256(raw).hexdigest()
        item["asset"] = f"photo_{i:02d}.jpg"
        crop_518(raw).save(ASSETS / item["asset"], quality=90, optimize=True)

    manifest = {
        "title": "How v2 turns photographs into masked atom geometry",
        "selection": "20 illustrated rows selected from the prospective 80-photo, 8-source mask panel; two support extremes per exact-identity source plus six mixed/confound-rich extras; seven source families; not a prevalence estimate.",
        "photo_identity": "only byte-identical canonical archive members resolved and verified by graph_pipeline/corpus_tars.py; equivalent-not-identical archive rows are excluded; global_index joins to the mask row",
        "mask_generation": str(MASK.relative_to(ROOT)),
        "mask_snapshot": json.load(open(MASK / "complete.json")),
        "examples": items,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    cards = "\n".join(card(item, i) for i, item in enumerate(items, 1))
    status_panels = '''
      <div class="status-grid">
        <article class="status-card"><span class="pill">complete</span><h3>Exterior mask and full-row application</h3><p>All 16.58M rows have E/C/U/invalid cell evidence. The candidate mask was reviewed prospectively; its confound-removal interval still crosses the preset target, so it is an operational control with residual uncertainty.</p></article>
        <article class="status-card"><span class="pill">complete</span><h3>Exact atom-space variance spectrum</h3><p>Measured over 848.2M retained region tokens. The coverage ladder on the prior panel is exact; split stability and photographic meanings are separate gates.</p></article>
        <article class="status-card"><span class="pill run">in progress</span><h3>Direct token neighbors, clusters and regions</h3><p>The pooled sketch is only a candidate generator. Candidate recall is being resolved before exact sparse-token reranking can define the neighbor graph; cluster comparisons and geographic regionalization follow that graph.</p></article>
      </div>'''
    html_doc = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>How v2 turns photographs into masked atom geometry</title><style>{CSS}</style></head><body><main class="page">
      <header class="hero"><div class="eyebrow">Swiss Landscape Signatures · v2 method explainer</div><h1>From photographs to a masked, location-aware atom field</h1><p>One photograph becomes two complementary descriptions: a global scene code and a set of spatially located region codes. A cell-level exterior mask controls which region tokens define the primary geometry; exact token comparisons then support clustering, axis interpretation and geographic characterization.</p><div class="stamp">Current geometry and regionalization are still in progress</div></header>
      <div class="stats"><div class="stat"><strong>16.58M</strong><span>source photographs in the full row index</span></div><div class="stat"><strong>848.23M</strong><span>retained 8×8 region tokens in the exterior-v1 mask</span></div><div class="stat"><strong>15.90M</strong><span>images with at least 8 retained cells</span></div><div class="stat"><strong>8 × 8</strong><span>region-token lattice; original cell locations preserved</span></div></div>
      <section><div class="section-head"><div><div class="section-num">Figure 01 · Two scales</div><h2>One image, two distinct atom dictionaries</h2></div><p>ViT-L supplies aligned local tokens for region atoms. DINOv3-7B supplies the global CLS vector for scene atoms. Their link is measured through images where both fire.</p></div><div class="figure">{svg_pipeline()}</div><p class="inline-note">The 33×33 ViT-L patch-token grid is fractionally pooled to 64 fixed 8×8 region tokens. The region SAE runs on those 1,024-dimensional tokens; it does not create 33×33 atom activations. Scene and region atoms live in different feature spaces. AIM-7B and V-JEPA2 remain cross-backbone characterization comparators; they do not replace this primary ViT-L region-token substrate.</p></section>
      <section><div class="section-head"><div><div class="section-num">Figure 02 · Dictionary learning</div><h2>How each sparse dictionary is trained</h2></div><p>A small, spatially and source-balanced fit sample learns a reusable dictionary. Inference then scores every corpus image or region cell.</p></div><div class="figure">{svg_sae()}</div><div class="callout">TopK = 64 and 32,768 atoms are properties of the registered sparse dictionaries. They do not set the number of explanatory axes or clusters. Axis dimensionality is measured separately from the retained-token variation.</div></section>
      <section><div class="section-head"><div><div class="section-num">Figure 03 · Confound control</div><h2>Mask cells, preserve the rest of the image field</h2></div><p>Only high-confidence exterior-consistent cells enter the primary token geometry. Uncertain cells remain visible in the record but are not treated as zero evidence.</p></div><div class="figure">{svg_mask()}</div><div class="key"><span><i class="swatch e"></i>E retained</span><span><i class="swatch c"></i>C removed</span><span><i class="swatch u"></i>U unresolved</span><span><i class="swatch x"></i>invalid / unavailable</span></div><div class="callout">The prospective mask review estimated 91.77% exterior-cell retention, 84.52% confound-cell removal, and 0.88% known-confound cells among retained known cells. The 95% interval for confound removal was 62.26–100%, crossing its 75% target. This supports an imperfect working control, not a claim that every retained cell is landscape-only.</div></section>
      <section><div class="section-head"><div><div class="section-num">Figure 04 · Twenty real examples</div><h2>Same coordinate lattice, different admitted support</h2></div><p>These 20 identity-verified photographs come from the prospective 80-photo mask panel. Selection deliberately spans low and high retained support and includes additional mixed Mapillary examples, so this gallery explains the mask rather than estimating how often confounds occur.</p></div><div class="key"><span><i class="swatch e"></i>E enters primary geometry</span><span><i class="swatch c"></i>C is excluded</span><span><i class="swatch u"></i>U is uncertain</span><span><i class="swatch x"></i>invalid / missing</span></div><div class="photo-grid">{cards}</div><p class="inline-note">Overlay cells cover the registered normalized crop and preserve the original 8×8 addresses. The mask works at region-cell scale: it does not trace object boundaries pixel by pixel, and whole-image captions are not mask evidence. The gallery excludes archive rows marked equivalent-not-identical to avoid implying exact image/token correspondence.</p></section>
      <section><div class="section-head"><div><div class="section-num">Figure 05 · Full-corpus geometry</div><h2>Compare token fields directly, then characterize structure</h2></div><p>The direct instrument compares sparse activations at observed positions. Pooled summaries can propose candidates; they do not define the final image distance.</p></div><div class="figure">{svg_geometry()}</div><div class="callout">The exact spectrum shows how many directions are needed to cover variance in this broad sparse-atom field. It does not select stable axes, prove landscape meaning, or imply that a single global axis set can describe every local context.</div></section>
      <section><div class="section-head"><div><div class="section-num">Current handoff state · 25 September 2026</div><h2>What is measured, and what remains to be earned</h2></div><p>Downstream conclusions will be tied to the direct-token metric and the frozen mask generation.</p></div>{status_panels}<p class="inline-note">After graph admission: compare co-equal clustering paradigms, recover geographic regions, test global and conditional axes, inspect source-balanced photographs at both poles, and characterize them using measured caption terms, DINO.txt associations, scene links and cross-backbone comparisons. Place metadata validates geographic organization; it does not tell us what a photograph depicts.</p></section>
      <footer class="footer"><b>Method sources:</b> <a href="../patch_stream_prereg.md">patch-stream registration</a> · <a href="../region_sae_prereg.md">region SAE registration</a> · <a href="../exterior_mask_v1_20260925.md">exterior mask v1</a> · <a href="../direct_atom_token_geometry_20260925.md">direct token geometry</a> · <a href="../sparse_atom_axes_20260925.md">sparse atom axes</a> · <a href="../CAMPAIGN_STATUS.md">live campaign status</a><br>Internal review visual. Photographs are examples, not a representative sample. DINO.txt words and captions inform interpretation; they are not the primary mask or automatic names.</footer>
    </main></body></html>'''
    (OUT / "index.html").write_text(html_doc)
    print(f"Wrote {OUT / 'index.html'}")
    print("Photos by source:", dict(Counter(x["source"] for x in items)))
    print("Support examples (E/C/U/invalid):", [(x["n_E"], x["n_C"], x["n_U"], x["n_invalid"]) for x in items])
    print("Canonical member identities:", Counter(x["tar_identity"] for x in items))


if __name__ == "__main__":
    main()
