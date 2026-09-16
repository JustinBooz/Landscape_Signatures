#!/usr/bin/env python
"""atlas_process.py — figure D1: the complete v2 process graph, generated from the code inventories
(`inventory/steps.md`: every step module with purpose / inputs / outputs / tests / marker, 194 lines derived from the
docstrings and the artifacts each file reads and writes; `inventory/models.md`: every model and data source).
Nodes: data sources · models · steps · certification batteries (markers). Edges: a step's declared inputs naming
another step or one of its artifacts; a model's consumers; the explicit PIPELINE_FLOW edges; a marker's checkers.
Outputs (figures/): D1_process.html (standalone SVG, pan/zoom, hover = purpose/inputs/outputs/tests/marker),
D1_process.png (print overview), D1_<section>.png (one legible page per section with its neighbours),
process_graph.json (the graph itself), D1_process.json (provenance sidecar)."""
import html, json, os, re, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); INV = os.path.join(HERE, "inventory"); OUT = os.path.join(HERE, "figures")

SECTIONS = ["Ingestion & corpus", "Embeddings & alignment", "Geometry & clustering", "WS1/WS2 structure probes",
            "Axes", "Language", "Interrogation & SAEs", "Regional atoms & regions", "Element atlas", "Gates & dedup", "Spatial leg", "Partition & atlas"]
MODEL_GROUPS = ["Frame embedding backbones", "Patch / region stream", "Text bridge", "Caption VLMs", "Sparse autoencoders",
                "3-D encoders", "Probes and clustering paradigms", "Diagnostics"]
COL = {"data": "#7a5c2e", "model": "#8e44ad", "step": "#2e6b8a", "test": "#3a7d44", "battery": "#b5651d"}
ALIASES = {"manifest": "build_corrected_manifest", "v2 manifest": "build_corrected_manifest", "mmap": "s02", "s02 mmap": "s02",
           "caption_terms_cache": "legc_corpus_extract", "fit_codes": "s36", "fit8_aligned": "extract_vitl_patch_stream",
           "text_patch_matrix": "dinotxt_bridge", "vocabulary": "legc_corpus_extract", "frame_units": "s39", "cell_layers": "s44",
           "variety_field": "s27dim", "zones_fullk": "s27dim", "labes": "extend_geodata", "geodata_enriched": "extend_geodata",
           "patch_stream": "extract_vitl_patch_stream", "region codes": "s36", "regional_atoms": "s39", "content_regions": "s44",
           "env_axes": "s38", "axes": "s32", "local_axes": "s34", "captions": "s30serve", "caption jsonl": "s30serve", "targeted": "s30serve",
           "extract_7b_embeddings": "extract_7b", "extract_aim_embeddings": "extract_aim", "extract_vjepa2_embeddings": "extract_vjepa2",
           "crop-fix": "reproject_fix", "native lane": "reshard_sequence_v2", "scrape": "mapillary_expansion_scrape", "scene_cloud": "sp_scene_cloud", "encode_scenes": "sp_encode_scenes",
           "record_stream": "sp_record_stream", "labes_joins": "extend_geodata", "geodata_enrich": "extend_geodata", "ea_common": "ea_common", "sources_registry": "sp_scene_cloud", "_pull_cantonal": "eu_fetch_ne",
           "GROUNDING_SOURCES": "acquire_proxies", "photos.parquet": "flickr_harvest", "commons photos": "commons_harvest", "tars": "build_corrected_manifest"}
FLOW = "s01>s02 s02>s03 s02>s04 s02>s09c s04>s05 s04>s09 s04>s07i s04>s07j s04>s04r s05>s06 s06>s07 s06>s08 s06>s10 s06>s11 s06>s12 s06>s13 s06>s07e s06>s11b s08>s14 s11>s14 s12>s14 s09>s07g s09>s07h s09>s07e s09c>s07h s09c>s07e s07i>s07g s13>s14 s11b>s14 s07h>s14 s02>s07l s17>s18 s18>s19".split()


def parse_pipe(path):
    rows, sec = [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("### ") or line.startswith("## "):
            sec = line.strip("# \n"); continue
        if line.startswith("`") and " | " in line:
            parts = [p.strip() for p in line.strip().strip("`").split("|")]
            rows.append((sec, parts))
    return rows


def norm_section(sec):
    for s in SECTIONS:
        if sec and sec.startswith(s.split(" (")[0].split(" &")[0]):
            return s
    return sec


def build():
    steps = {}
    for sec, p in parse_pipe(os.path.join(INV, "steps.md")):
        if len(p) < 7 or sec is None or sec.startswith("Battery") or sec.startswith("Notes"):
            continue
        sid = p[0].split("/")[0].strip()
        steps[sid] = dict(id=sid, type="step", section=norm_section(sec), file=p[1], purpose=p[2], inputs=p[3], outputs=p[4], tests=p[5], marker=p[6])
    models, data = {}, {}
    grp = None
    for line in open(os.path.join(INV, "models.md"), encoding="utf-8"):
        if line.startswith("## ") or line.startswith("# "):
            grp = line.strip("# \n"); continue
        if " | " not in line or line.startswith("Status") or line.startswith("Format"):
            continue
        p = [x.strip() for x in line.strip().split("|")]
        if grp in MODEL_GROUPS and len(p) >= 7:
            mid = p[0]; models[mid] = dict(id=mid, type="model", section=grp, family=p[1], source=p[2], role=p[3], consumers=p[4], params=p[5], env=p[6])
        elif grp and (grp.startswith("Image corpora") or grp.startswith("Terrain") or grp.startswith("Indicators")) and len(p) >= 3:
            did = p[0]; data[did] = dict(id=did, type="data", section=grp.split(" (")[0], what=p[1], enters=p[2])
    tok = re.compile(r"[A-Za-z0-9_./-]+")
    STOP = {"parquet", "marker", "json", "npz", "npy", "csv", "outputs", "output", "inputs", "report", "verdict", "notes", "figures", "tables", "tar", "tars", "same", "lane", "store"}
    def art_tokens(text):
        out = set()
        for w in re.split(r"[ ,;()\[\]{}<>*\"'`]+", text):
            w = w.strip(".:/").lower()
            if len(w) >= 6 and re.search(r"[_.\-0-9]", w) and w not in STOP and not w.endswith((".parquet", ".marker", ".json", ".npz", ".npy", ".csv", ".md")):
                out.add(w)
            b = re.sub(r"\.(parquet|marker|json|npz|npy|csv|md|txt|tar)$", "", w)
            if len(b) >= 6 and re.search(r"[_\-0-9]", b) and b not in STOP:
                out.add(b)
        return out
    producers = {}
    for sid, s in steps.items():
        for a in art_tokens(s["outputs"]):
            producers.setdefault(a, set()).add(sid)

    def refs(text, self_id=None):
        found = set(); t = text.lower()
        for k, v in ALIASES.items():
            if k in t and v in steps and v != self_id:
                found.add(v)
        for w in tok.findall(text):
            w0 = re.sub(r"\.py$", "", w).replace("_embeddings", "")
            for cand in (w, w0, w0.split("/")[-1]):
                if cand in steps and cand != self_id:
                    found.add(cand)
        return found
    edges = set()
    for sid, s in steps.items():
        for src in refs(s["inputs"], sid):
            edges.add((src, sid))
        for a in art_tokens(s["inputs"]):
            for src in producers.get(a, ()):
                if src != sid:
                    edges.add((src, sid))
    for e in FLOW:
        a, b = e.split(">")
        if a in steps and b in steps:
            edges.add((a, b))
    for mid, m in models.items():
        for dst in refs(m["consumers"]):
            edges.add((mid, dst))
    for did, d in data.items():
        for dst in refs(d["enters"]):
            edges.add((did, dst))
    # batteries (markers) as nodes: written-by and required-by relations from the marker column
    batt = {}
    for sid, s in steps.items():
        for mk in re.findall(r"[A-Z0-9_]+\.marker", s["marker"] + " " + s["tests"]):
            b = batt.setdefault(mk, dict(id=mk, type="battery", section="Certification markers", checkers=set()))
            b["checkers"].add(sid); edges.add((mk, sid))
    for b in batt.values():
        b["checkers"] = sorted(b["checkers"])
    nodes = {**data, **models, **steps, **batt}
    edges = sorted(e for e in edges if e[0] in nodes and e[1] in nodes and e[0] != e[1])
    return nodes, edges


def layout(nodes):
    cols = [("Image corpora", "data"), ("Terrain / point clouds", "data"), ("Indicators, typologies, administrative layers", "data")] + \
           [(g, "model") for g in MODEL_GROUPS] + [(s, "step") for s in SECTIONS] + [("Certification markers", "battery")]
    pos, colx = {}, {}
    x = 0
    for name, typ in cols:
        members = sorted([n for n in nodes.values() if n["type"] == typ and n["section"] == name], key=lambda n: n["id"])
        if not members:
            continue
        colx[name] = x
        for r, n in enumerate(members):
            pos[n["id"]] = (x, r)
        x += 1
    return pos, colx


def svg_html(nodes, edges, pos, colx):
    CW, RH, W, H = 330, 26, 300, 20
    maxr = max(r for _, r in pos.values()) + 1
    width = (max(x for x, _ in pos.values()) + 1) * CW + 40; height = maxr * RH + 80
    def xy(i):
        x, r = pos[i]; return 20 + x * CW, 60 + r * RH
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="10">',
             '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#999"/></marker></defs>',
             f'<rect width="{width}" height="{height}" fill="#111"/>']
    for name, x in colx.items():
        parts.append(f'<text x="{20 + x * CW}" y="40" fill="#ddd" font-size="12" font-weight="bold">{html.escape(name)}</text>')
    for a, b in edges:
        (xa, ya), (xb, yb) = xy(a), xy(b); x1, y1 = xa + W, ya + H / 2; x2, y2 = xb, yb + H / 2
        if xb <= xa:
            x1, x2 = xa + W / 2, xb + W / 2; y1, y2 = ya + H, yb
        parts.append(f'<path class="e" data-a="{html.escape(a)}" data-b="{html.escape(b)}" d="M{x1:.0f},{y1:.0f} C{(x1 + x2) / 2:.0f},{y1:.0f} {(x1 + x2) / 2:.0f},{y2:.0f} {x2:.0f},{y2:.0f}" fill="none" stroke="#777" stroke-opacity="0.35" stroke-width="1" marker-end="url(#ah)"/>')
    for i, n in nodes.items():
        if i not in pos:
            continue
        x, y = xy(i); tip = {k: v for k, v in n.items() if k not in ("id", "type")}
        title = html.escape("\n".join(f"{k}: {v}" for k, v in tip.items()))
        label = html.escape(i if len(i) <= 44 else i[:42] + "…")
        sub = html.escape((n.get("purpose") or n.get("role") or n.get("what") or "")[:52])
        parts.append(f'<g class="n" data-id="{html.escape(i)}"><title>{title}</title><rect x="{x}" y="{y}" width="{W}" height="{H}" rx="4" fill="{COL[n["type"]]}" stroke="#fff" stroke-width="0.5"/>'
                     f'<text x="{x + 5}" y="{y + 9}" fill="#fff" font-weight="bold">{label}</text><text x="{x + 5}" y="{y + 18}" fill="#eee" font-size="7.5">{sub}</text></g>')
    parts.append("</svg>")
    svg = "\n".join(parts)
    legend = " · ".join(f'<span style="color:{c}">■</span> {k}' for k, c in COL.items() if k != "test")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>v2 process graph</title>
<style>body{{margin:0;background:#111;color:#ddd;font-family:Helvetica,Arial,sans-serif}} #bar{{position:fixed;top:0;left:0;right:0;padding:6px 12px;background:#222;font-size:13px;z-index:2}}
#view{{position:absolute;top:34px;left:0;right:0;bottom:0;overflow:hidden;cursor:grab}} svg{{transform-origin:0 0}} .n:hover rect{{stroke:#ff6;stroke-width:2}} .e.hl{{stroke:#ff6;stroke-opacity:1;stroke-width:2}} #q{{width:220px}}</style></head>
<body><div id="bar"><b>v2 process graph</b> — {len(nodes)} nodes, {len(edges)} edges, generated {time.strftime('%F %T')} from inventory/steps.md + models.md · drag to pan, wheel to zoom, hover a node for purpose / inputs / outputs / tests / marker, click to highlight its edges · {legend}
&nbsp; find: <input id="q" placeholder="node id…"></div><div id="view">{svg}</div>
<script>
const v=document.getElementById('view'),s=v.querySelector('svg');let k=0.6,tx=0,ty=0,drag=null;function ap(){{s.style.transform=`translate(${{tx}}px,${{ty}}px) scale(${{k}})`}}ap();
v.addEventListener('wheel',e=>{{e.preventDefault();const f=e.deltaY<0?1.15:1/1.15;const r=v.getBoundingClientRect();const mx=e.clientX-r.left,my=e.clientY-r.top;tx=mx-(mx-tx)*f;ty=my-(my-ty)*f;k*=f;ap()}},{{passive:false}});
v.addEventListener('mousedown',e=>{{drag=[e.clientX-tx,e.clientY-ty]}});window.addEventListener('mouseup',()=>drag=null);window.addEventListener('mousemove',e=>{{if(drag){{tx=e.clientX-drag[0];ty=e.clientY-drag[1];ap()}}}});
s.querySelectorAll('.n').forEach(g=>g.addEventListener('click',()=>{{const id=g.dataset.id;s.querySelectorAll('.e').forEach(p=>p.classList.toggle('hl',p.dataset.a===id||p.dataset.b===id))}}));
document.getElementById('q').addEventListener('change',e=>{{const g=[...s.querySelectorAll('.n')].find(x=>x.dataset.id.toLowerCase().includes(e.target.value.toLowerCase()));if(g){{const r=g.querySelector('rect');k=1;tx=-r.x.baseVal.value+200;ty=-r.y.baseVal.value+200;ap();g.dispatchEvent(new Event('click'))}}}});
</script></body></html>"""


def draw_png(nodes, edges, pos, colx, path, keep=None, title=""):
    sub = {i for i in pos if keep is None or i in keep}
    xs = sorted({pos[i][0] for i in sub}); xmap = {x: j for j, x in enumerate(xs)}
    rows = {}
    for i in sorted(sub, key=lambda i: (pos[i][0], pos[i][1])):
        rows.setdefault(pos[i][0], []).append(i)
    P = {i: (xmap[pos[i][0]] * 3.6, -rows[pos[i][0]].index(i) * 0.7) for i in sub}
    maxr = max(len(v) for v in rows.values()); fig = plt.figure(figsize=(max(8, 3.8 * len(xs)), max(4, 0.42 * maxr + 1.5)), dpi=130)
    ax = fig.add_subplot(111); fig.patch.set_facecolor("#111"); ax.set_facecolor("#111"); ax.axis("off")
    for a, b in edges:
        if a in P and b in P:
            (xa, ya), (xb, yb) = P[a], P[b]
            if abs(xa - xb) < 1e-6:      # same column: loop out on the right
                ax.add_patch(FancyArrowPatch((xa + 3.0, ya), (xb + 3.0, yb), arrowstyle="-|>", mutation_scale=7, color="#f2c14e", lw=0.7, alpha=0.8, connectionstyle="arc3,rad=-0.5"))
            elif xb > xa:
                ax.add_patch(FancyArrowPatch((xa + 3.0, ya), (xb, yb), arrowstyle="-|>", mutation_scale=7, color="#bbb", lw=0.6, alpha=0.75, connectionstyle="arc3,rad=0.05"))
            else:                        # backward edge
                ax.add_patch(FancyArrowPatch((xa, ya), (xb + 3.0, yb), arrowstyle="-|>", mutation_scale=7, color="#e07b7b", lw=0.6, alpha=0.75, connectionstyle="arc3,rad=0.25"))
    for i in sub:
        x, y = P[i]; n = nodes[i]
        ax.add_patch(FancyBboxPatch((x, y - 0.3), 3.0, 0.6, boxstyle="round,pad=0.02", fc=COL[n["type"]], ec="w", lw=0.3))
        ax.text(x + 0.08, y + 0.1, (i[:42] + ("…" if len(i) > 42 else "")), color="w", fontsize=6.5, va="center", fontweight="bold")
        sub_t = (n.get("purpose") or n.get("role") or n.get("what") or ", ".join(n.get("checkers", [])[:6]))[:70]
        ax.text(x + 0.08, y - 0.15, sub_t, color="#eee", fontsize=4.8, va="center")
    for name, x in colx.items():
        if x in xmap:
            ax.text(xmap[x] * 3.6, 0.7, name, color="#ddd", fontsize=8, fontweight="bold")
    ax.text(0, -0.7 * maxr - 0.3, "edges: grey = forward (left→right) · yellow = within a column · red = backward (a later column feeding an earlier one)", color="#aaa", fontsize=7)
    ax.set_xlim(-0.5, len(xs) * 3.6); ax.set_ylim(-0.7 * maxr - 0.6, 1.3)
    ax.set_title(title, color="w", fontsize=11, loc="left")
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight"); plt.close(fig)


def main():
    t0 = time.time(); nodes, edges = build(); pos, colx = layout(nodes)
    json.dump(dict(nodes=list(nodes.values()), edges=edges, positions=pos, columns=colx), open(os.path.join(OUT, "process_graph.json"), "w"), indent=1, default=list)
    open(os.path.join(OUT, "D1_process.html"), "w", encoding="utf-8").write(svg_html(nodes, edges, pos, colx))
    draw_png(nodes, edges, pos, colx, os.path.join(OUT, "D1_process.png"), title=f"v2 process graph — {len(nodes)} nodes, {len(edges)} edges (data · models · steps · batteries)")
    pages = []
    for sec in SECTIONS + ["Certification markers"]:
        core = {i for i, n in nodes.items() if n["section"] == sec}
        if not core:
            continue
        nb = {a for a, b in edges if b in core} | {b for a, b in edges if a in core}
        fn = "D1_" + re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") + ".png"
        draw_png(nodes, edges, pos, colx, os.path.join(OUT, fn), keep=core | nb, title=f"{sec} — {len(core)} nodes with their direct neighbours"); pages.append(fn)
    by_type = {t: sum(1 for n in nodes.values() if n["type"] == t) for t in COL if t != "test"}
    json.dump(dict(figure="D1_process", made=time.strftime("%FT%T"), inputs=["v2/atlas/inventory/steps.md", "v2/atlas/inventory/models.md"], n_nodes=len(nodes), n_edges=len(edges), by_type=by_type, pages=pages,
                   seconds=round(time.time() - t0, 1)), open(os.path.join(OUT, "D1_process.json"), "w"), indent=1)
    print(f"nodes {len(nodes)} {by_type}; edges {len(edges)}; pages {len(pages)}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
