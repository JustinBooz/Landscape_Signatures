#!/usr/bin/env python3
"""Render the pipeline + validation map as a laid-out SVG graphic.

Companion to PIPELINE_FLOW.md (same content, graphic form). Each box carries a
one-sentence description. Pure stdlib; emits graph_pipeline/pipeline_flow.svg.
PNG export is done by the caller (playwright screenshot). Regenerate after
material pipeline changes.
"""
from html import escape
from pathlib import Path

W, H = 2720, 1710
NW, NH, GX, GY, PAD, TIT = 260, 92, 14, 12, 18, 30
DSZ, DLH, DCH = 10.8, 14, 42          # desc font size, line height, wrap chars

C = {
    "core":  "#4a8fdf", "test": "#eda100", "gate": "#e05a44",
    "bat":   "#3aa565", "ws":   "#a875e8", "infra": "#7f8694",
}
BG, PANEL, NODE = "#0a0c10", "#12151c", "#181c24"

svg = []
defs = f"""
<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#ffffff" opacity="0.75"/>
  </marker>
  <marker id="arrR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{C['gate']}"/>
  </marker>
  <marker id="arrG" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{C['bat']}"/>
  </marker>
</defs>"""

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

def wrap(s, maxc=DCH):
    out, line = [], ""
    for w_ in s.split():
        if line and len(line) + 1 + len(w_) > maxc:
            out.append(line); line = w_
        else:
            line = f"{line} {w_}".strip()
    if line:
        out.append(line)
    return out[:4]

def text(x, y, s, size=13, w=400, fill="#fff", anchor="start", ls="0", opac=1.0):
    svg.append(
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{w}" fill="{fill}" text-anchor="{anchor}" '
        f'letter-spacing="{ls}" opacity="{opac}">{escape(s)}</text>')

def panel(x, y, w, h, title, color, note=""):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" '
               f'fill="{PANEL}" stroke="{color}" stroke-opacity="0.45" stroke-width="1"/>')
    svg.append(f'<rect x="{x+PAD}" y="{y+13}" width="10" height="10" fill="{color}"/>')
    text(x + PAD + 18, y + 22, title, size=12.5, w=700, ls="1.6")
    if note:
        text(x + w - PAD, y + 22, note, size=10.5, w=400, anchor="end", opac=0.75)

class P:
    def __init__(self, x, y, cols, rows, title, color, note=""):
        self.x, self.y, self.color = x, y, color
        self.w = PAD * 2 + cols * NW + (cols - 1) * GX
        self.h = PAD + TIT + rows * NH + (rows - 1) * GY + PAD
        panel(x, y, self.w, self.h, title, color, note)
    def node(self, c, r, l1, desc, kind=None, dashed=False, big=False):
        kind = kind or self.color
        x = self.x + PAD + c * (NW + GX)
        y = self.y + PAD + TIT + r * (NH + GY)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        sw = 2.4 if big else 1.4
        svg.append(f'<rect x="{x}" y="{y}" width="{NW}" height="{NH}" rx="4" '
                   f'fill="{NODE}" stroke="{kind}" stroke-width="{sw}"{dash}/>')
        text(x + NW / 2, y + 21, l1, size=13, w=700, anchor="middle")
        for i, ln in enumerate(wrap(desc)):
            text(x + NW / 2, y + 39 + i * DLH, ln, size=DSZ, anchor="middle", opac=0.82)
        return (x, y)

def edge(pts, color="#ffffff", opac=0.5, wdt=1.3, marker="arr", dash=""):
    d = "M" + " L".join(f"{px},{py}" for px, py in pts)
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-opacity="{opac}" '
               f'stroke-width="{wdt}" marker-end="url(#{marker})"{dd}/>')

def hedge(a, b):
    edge([(a[0] + NW, a[1] + NH / 2), (b[0], b[1] + NH / 2)])

def vedge(a, b):
    edge([(a[0] + NW / 2, a[1] + NH), (b[0] + NW / 2, b[1])])

# ---------------------------------------------------------------- title
svg.append(f'<rect width="{W}" height="{H}" fill="{BG}"/>')
text(44, 52, "SWISS LANDSCAPE SIGNATURES · PIPELINE AND VALIDATION MAP",
     size=26, w=800, ls="1")
text(44, 78, "7,215,142 images · 3 vision backbones · every compute step, test, gate and certification",
     size=13.5, opac=0.8)
legend = [("compute", "core"), ("test / instrument", "test"), ("hard gate", "gate"),
          ("known-answer battery", "bat"), ("structure + interpretation", "ws"),
          ("infrastructure", "infra")]
lx = W - 44
for name, key in reversed(legend):
    tw = len(name) * 6.6 + 24
    lx -= tw
    svg.append(f'<rect x="{lx}" y="{40}" width="11" height="11" fill="{C[key]}"/>')
    text(lx + 17, 50, name, size=11, opac=0.85)
    lx -= 26

# ---------------------------------------------------------------- tier A
yA = 108
pa = P((W - (PAD * 2 + 5 * NW + 4 * GX)) / 2, yA, 5, 1,
       "INGESTION AND ENRICHMENT · PER BACKBONE ×3", C["infra"])
A1 = pa.node(0, 0, "Mapillary scrape",
             "Street-level photos covering all of Switzerland are pulled from Mapillary into archive shards.")
A2 = pa.node(1, 0, "Embedding extraction",
             "Every photo becomes a fingerprint vector under three independent vision models: DINOv3 7B, ViT-H and V-JEPA 2.")
A3 = pa.node(2, 0, "Location sidecars",
             "Each frame gains exact distances to roads, rail, water and buildings plus 36 official landscape indicators.")
A4 = pa.node(3, 0, "Cross-variant row map",
             "An exact-coordinates key aligns the same photo across backbones so cross-model joins are correct.")
A5 = pa.node(4, 0, "Alignment repair markers",
             "Validity markers certify the repaired alignment; sidecars and cross-model results are trusted only after them.")
hedge(A1, A2); hedge(A2, A3); hedge(A3, A4); hedge(A4, A5)

# ---------------------------------------------------------------- tier B
yB = yA + pa.h + 54
pb = P((W - (PAD * 2 + 8 * NW + 7 * GX)) / 2, yB, 8, 2,
       "CORE PIPELINE s01–s14 · CANONICAL = RAW EMBEDDINGS, ZERO DIMENSIONALITY REDUCTION",
       C["core"])
B01 = pb.node(0, 0, "s01 manifest",
              "Builds the master table mapping all 7.2M image ids to Swiss LV95 coordinates and shard locations.")
B02 = pb.node(1, 0, "s02 normalize",
              "L2-normalizes every embedding so cosine equals Euclidean, stored as a compact float16 memory map.")
B04 = pb.node(2, 0, "s04 GPU kNN",
              "Finds each image's nearest visual neighbours with GPU FAISS at k = 50, 100 and 200.")
B05 = pb.node(3, 0, "s05 SNN-Jaccard graph",
              "Links images by how strongly their neighbour lists overlap, which is robust to raw-distance noise.")
B06 = pb.node(4, 0, "s06 Leiden (GPU)",
              "Finds densely connected communities across a 13-run resolution grid and repeated random seeds.")
B07 = pb.node(5, 0, "s07·b·c stability",
              "Scores community stability across seeds, per-cluster confidence, and agreement across DR tiers.",
              kind=C["test"])
B08 = pb.node(6, 0, "s08 medoids",
              "Extracts each community's most central image as its canonical visual representative.")
B14 = pb.node(7, 0, "s14 FINAL ASSEMBLY",
              "Merges every validation column into the master per-image table and sets the candidate flag.", big=True)
B13 = pb.node(0, 1, "s13 negative controls",
              "100 label permutations yield empirical p-values and FDR q, calibrating every threshold against chance.",
              kind=C["test"])
B03 = pb.node(1, 1, "s03 PCA / UMAP tiers",
              "Compressed views kept strictly as diagnostic baselines; the canonical path clusters raw embeddings.",
              dashed=True)
B09 = pb.node(2, 1, "s09 HDBSCAN + FINCH",
              "Density clustering over a GPU spanning tree, plus FINCH, run as co-equal paradigms beside Leiden.")
B9C = pb.node(3, 1, "s09c soft mixture",
              "A soft mixture gives every image graded memberships; the only paradigm that measures transitions.")
B10 = pb.node(4, 1, "s10 UMAP layouts",
              "Two-dimensional layouts for visual inspection only, never interpreted as clusters.", dashed=True)
B11 = pb.node(5, 1, "s11 spatial validation",
              "Checks each community's geographic coherence on capped samples, never all pairs.", kind=C["test"])
B12 = pb.node(6, 1, "s12 STL overlay",
              "Overlays communities on the official Swiss landscape typology, scoring purity and entropy.",
              kind=C["test"])
BGT = pb.node(7, 1, "CANDIDATE GATES",
              "A community becomes a candidate signature only by passing FDR q, nuisance flags and the paradigm gate.",
              kind=C["gate"], big=True)
hedge(B01, B02); hedge(B02, B04); hedge(B04, B05); hedge(B05, B06)
hedge(B06, B07); hedge(B08, B14)
edge([(B06[0] + NW * 0.8, B06[1]), (B06[0] + NW * 0.8, B06[1] - 12),
      (B08[0] + NW / 2, B08[1] - 12), (B08[0] + NW / 2, B08[1])])
vedge(B02, B03); vedge(B04, B09); vedge(B06, B10)
edge([(BGT[0] + NW / 2, BGT[1]), (B14[0] + NW / 2, B14[1] + NH)],
     color=C["gate"], opac=1, wdt=2.6, marker="arrR")

edge([(A2[0] + NW / 2, yA + pa.h), (A2[0] + NW / 2, yB)], opac=0.7, wdt=1.8)
text(A2[0] + NW / 2 + 10, yB - 18, "7.2M aligned rows, per backbone", size=11, opac=0.7)

# ---------------------------------------------------------------- tier C
yC = yB + pb.h + 58
w1 = PAD * 2 + 3 * NW + 2 * GX
w2 = PAD * 2 + 2 * NW + 1 * GX
gap = 26
total = w1 + 3 * w2 + 3 * gap
x0 = (W - total) / 2
pc1 = P(x0, yC, 3, 2, "CONTINUUM-VS-ARCHIPELAGO INSTRUMENTS", C["test"], note="full 7.2M · never subsampled")
I1 = pc1.node(0, 0, "s07i H0 topology",
              "Counts genuinely separate pieces via the kNN minimum spanning tree, with bridge artifacts corrected.")
I2 = pc1.node(1, 0, "s07g clusterability",
              "Dip test, TwoNN, the certified mode-persistence gap and HDBSCAN noise each ask: lumpy or smooth?")
I3 = pc1.node(2, 0, "s07j ID cross-check",
              "Second-opinion intrinsic dimension from neighbour statistics; TwoNN is an upper indication only.")
I4 = pc1.node(0, 1, "s07m bias-robust ID",
              "Saturation-corrected estimators put the true degrees of freedom near 25, 20 and 13 per backbone.")
I5 = pc1.node(1, 1, "s07k sensitivity",
              "Re-runs the verdict across 546 parameter settings; not one returns an archipelago reading.")
hedge(I1, I2)
pc2 = P(x0 + w1 + gap, yC, 2, 2, "CROSS-PARADIGM", C["gate"])
G1 = pc2.node(0, 0, "s07h paradigm gate",
              "Required: a community must be recovered by density clustering and show genuine modal separation.",
              big=True)
G2 = pc2.node(1, 0, "s07e consensus",
              "Co-association across backbones, representations and paradigms keeps what survives everything.",
              kind=C["test"])
G3 = pc2.node(0, 1, "s07f config benchmark",
              "Benchmarks configurations as a support result; no representation is ever crowned the answer.",
              kind=C["test"])
G4 = pc2.node(1, 1, "disagreement = finding",
              "Paradigm disagreement is information: a graph slice of a gradient rather than a dense type.",
              kind=C["test"], dashed=True)
pc3 = P(x0 + w1 + w2 + 2 * gap, yC, 2, 2, "NUISANCE + EXTERNAL", C["test"])
N1 = pc3.node(0, 0, "s11b nuisance control",
              "Flags communities driven by capture artifacts such as source, uploader type or season.")
N2 = pc3.node(1, 0, "s12b STL enrichment",
              "Scores typology agreement against a chance-aware coverage baseline instead of raw purity.")
N3 = pc3.node(0, 1, "s11c location weighting",
              "Re-checks community size and coherence with locations, not frames, weighted equally.")
N4 = pc3.node(1, 1, "s04 recall audit",
              "Verifies the production kNN index against exact search so the graph's edges are trustworthy.")
pc4 = P(x0 + w1 + 2 * w2 + 3 * gap, yC, 2, 2, "STATISTICAL BOUNDS · PRE-REGISTERED", C["test"])
T1 = pc4.node(0, 0, "s21 MDE floor",
              "States the smallest discrete structure the instruments could still have detected.")
T2 = pc4.node(1, 0, "s22 block bootstrap",
              "Confidence intervals resample whole 50 km spatial blocks, respecting geographic dependence.")
T3 = pc4.node(0, 1, "s23 n-eff audit",
              "Measures how many independent observations the spatially correlated data is really worth.")
T4 = pc4.node(1, 1, "s24 PERMANOVA",
              "Splits embedding variance by cause: geography beats capture nuisance on DINOv3; V-JEPA 2 excepted.")

edge([(pb.x + pb.w / 2, yB + pb.h), (pb.x + pb.w / 2, yC)], opac=0.7, wdt=1.8)
text(pb.x + pb.w / 2 + 10, yC - 8, "partitions · kNN · probabilities feed every validation layer",
     size=11, opac=0.7)
edge([(G1[0] + NW / 2, G1[1]), (G1[0] + NW / 2, yC - 30), (BGT[0] + NW / 2, yC - 30),
      (BGT[0] + NW / 2, BGT[1] + NH)], color=C["gate"], opac=0.95, wdt=2, marker="arrR")
edge([(B13[0] + NW / 2, B13[1] + NH), (B13[0] + NW / 2, yC - 46), (BGT[0] + NW / 3, yC - 46),
      (BGT[0] + NW / 3, BGT[1] + NH)], color=C["gate"], opac=0.55, wdt=1.4, marker="arrR")
edge([(N1[0] + NW * 0.75, N1[1]), (N1[0] + NW * 0.75, yC - 30)],
     color=C["gate"], opac=0.55, wdt=1.4, marker="arrR")
text(N1[0] + NW * 0.75 + 8, yC - 34, "→ gates", size=10.5, fill=C["gate"], opac=0.9)

# ---------------------------------------------------------------- tier D
yD = yC + pc1.h + 56
wD1 = PAD * 2 + 3 * NW + 2 * GX
wD2 = PAD * 2 + 2 * NW + 1 * GX
xD = (W - (wD1 + wD2 + gap)) / 2
pd1 = P(xD, yD, 3, 2, "KNOWN-ANSWER SYNTHETIC BATTERY", C["bat"], note="certifies every instrument · re-runs on any estimator change")
K1 = pd1.node(0, 0, "core battery",
              "Runs the real steps on synthetic data with known answers: blobs, continuum, known dimensions, doses, bridges.")
K2 = pd1.node(1, 0, "V1 gap → retired",
              "V1 misread a known continuum and was retired; the V2 rebuild is certified on genuine density modes.")
K3 = pd1.node(2, 0, "drowned archipelago",
              "Plants a true archipelago under a realistic noise tail; instruments still detect it at the real tail mass.")
K4 = pd1.node(0, 1, "axes32 subspace rerun",
              "Re-runs the whole chain inside the 32-axis signal subspace: no gaps appear and structure survives.")
K5 = pd1.node(1, 1, "image-level control",
              "Planned: a discrete-by-construction image corpus must read as an archipelago end to end.", dashed=True)
hedge(K1, K2)
pd2 = P(xD + wD1 + gap, yD, 2, 2, "CROSS-REPRESENTATION GEOMETRY", C["test"])
X1 = pd2.node(0, 0, "s07l concordance",
              "Asks whether two models agree on manifold shape even where their partitions differ, versus nulls.")
X2 = pd2.node(1, 0, "corrected AMI 0.68",
              "Cross-backbone partition agreement computed only through the repaired alignment map.")
X3 = pd2.node(0, 1, "shared continuum verdict",
              "Geometry agrees while cut lines diverge: arbitrary cuts through one shared gradient.",
              kind=C["test"], dashed=True)
X4 = pd2.node(1, 1, "V-JEPA2 caveat carried",
              "The cross-family model matches the shape but is dominated by capture source; carried openly.",
              kind=C["test"], dashed=True)
edge([(K2[0] + NW / 2, yD), (K2[0] + NW / 2, yC + pc1.h)],
     color=C["bat"], opac=0.9, wdt=1.8, marker="arrG", dash="6 5")
text(K2[0] + NW / 2 + 10, yD - 20, "certifies the instrument row", size=11, fill=C["bat"], opac=0.95)

# ---------------------------------------------------------------- tier E
yE = yD + pd1.h + 56
wE1 = PAD * 2 + 3 * NW + 2 * GX
wE2 = PAD * 2 + 4 * NW + 3 * GX
xE = (W - (wE1 + wE2 + gap)) / 2
pe1 = P(xE, yE, 3, 2, "WS1 · WS2 STRUCTURE PROBES s15–s20", C["ws"], note="reads core embeddings + labels")
W1_ = pe1.node(0, 0, "s15 localizability",
               "Maps how geographically identifiable each frame looks, against a coverage-matched null.")
W2_ = pe1.node(1, 0, "s16 gradient edges",
               "Maps where visual character changes fastest; edges match typology borders at 2.4 to 2.7 times chance.")
W6_ = pe1.node(2, 0, "s20 STL × scale",
               "Tests agreement with the official typology across spatial scales against a mosaic null.")
W3_ = pe1.node(0, 1, "s17 spatial units",
               "Builds the nested administrative and hexagonal units that the geometry probes run over.")
W4_ = pe1.node(1, 1, "s18 global frame",
               "Fits one shared low-rank ruler to split country-wide variation from local variation.")
W5_ = pe1.node(2, 1, "s19 unit geometry (GPU)",
               "Matched-n dimension per unit shows local frames rotate rather than nest inside coarser ones.")
hedge(W3_, W4_); hedge(W4_, W5_)
pe2 = P(xE + wE1 + gap, yE, 4, 2, "WS3 INTERPRETATION AND GROUNDING", C["ws"], note="reads core embeddings + labels")
Y1 = pe2.node(0, 0, "32-axis atlas (MCCA)",
              "Cross-model CCA yields 32 shared axes; an identity gate proves 1–16 reproduce the registered set.")
Y2 = pe2.node(1, 0, "image-QC gate",
              "Calibrated detectors drop corrupt images from naming samples; communities are badged, never filtered.")
Y3 = pe2.node(2, 0, "two-VLM captioning",
              "Two independent describers caption pole images and grounded patches; only consensus survives.")
Y4 = pe2.node(3, 0, "pole terms",
              "Contrastive scoring distils the captions into each pole's defining vocabulary.")
Y6 = pe2.node(0, 1, "48 archetypes",
              "Summarizes the cloud as 48 extreme reference looks, every image a convex blend of them.")
Y7 = pe2.node(1, 1, "K-sweep 8–128",
              "K swept 8 to 128 under a pre-stated rule: there is no natural count, so 48 is a convention.")
Y8 = pe2.node(2, 1, "persistence atlas",
              "Records which communities persist across backbones and representations.")
Y5 = pe2.node(3, 1, "WS3d causal ablation",
              "Erases each named concept from photos and checks the axis score moves versus random patches.", big=True)
hedge(Y1, Y2); hedge(Y2, Y3); hedge(Y3, Y4); vedge(Y4, Y5); hedge(Y6, Y7)

# ---------------------------------------------------------------- tier F
yF = yE + pe1.h + 46
fw = PAD * 2 + 2 * NW + GX
fx = (W - fw) / 2
svg.append(f'<rect x="{fx}" y="{yF}" width="{fw}" height="56" rx="5" '
           f'fill="{NODE}" stroke="{C["infra"]}" stroke-width="1.4"/>')
text(fx + fw / 2, yF + 24, "DOWNSTREAM CONSUMERS", size=13, w=700, anchor="middle")
text(fx + fw / 2, yF + 42, "The continuous location-to-look field model and the public atlas consume the validated outputs.",
     size=10.8, anchor="middle", opac=0.82)
edge([(W / 2, yE + pe1.h), (W / 2, yF)], opac=0.6, wdt=1.6)

text(44, H - 22, "Rigor finish order: s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14 · step detail: graph_pipeline/PIPELINE_FLOW.md",
     size=11, opac=0.55)

out = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'viewBox="0 0 {W} {H}">{defs}' + "".join(svg) + "</svg>")
Path(__file__).with_name("pipeline_flow.svg").write_text(out)
print(f"wrote pipeline_flow.svg ({len(out)/1e3:.0f} kB)")
