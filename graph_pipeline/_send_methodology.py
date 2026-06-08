#!/usr/bin/env python3
"""Post a multi-part methodology primer to the Slack WEBHOOK_URL (read from env)."""
import os, sys, json, time, urllib.request

URL = os.environ.get("WEBHOOK_URL")
if not URL:
    sys.exit("WEBHOOK_URL not set")

MESSAGES = [
# 1
"""🧭 *Swiss Landscape Signatures — methodology primer (1/15)*
A guided tour of what the pipeline does, what it assumes, and how we stress-test it. No topology/stats background needed — I'll build the intuition for each idea. Read in order; each part stands alone.

*One-sentence version:* we take 7.2M street-level photos of Switzerland, turn each into a numeric "fingerprint" with a vision model, and ask a disciplined question — _is there real, robust visual structure in the Swiss landscape (genuine "types"), or is it one smooth continuum with no natural divisions?_ Everything else is machinery to answer that honestly.""",
# 2
"""🎯 *What we are (and aren't) claiming (2/15)*
We do *not* claim "the algorithm discovered landscape types." Clustering algorithms _always_ return clusters, whether or not real groups exist — feed them pure noise and they'll still draw boundaries. So the scientific content isn't "we ran clustering"; it's *which apparent groups survive being attacked from many independent directions.*

A group that holds up across different methods, parameters, and two different vision models is a _candidate landscape signature_. One that appears in only one setting is an artifact. The entire pipeline exists to make that distinction rigorously.""",
# 3
"""🖼️ *Step 0 — images → embeddings (3/15)*
Each photo passes through *DINOv3*, a self-supervised vision model, which outputs an *embedding*: a list of 4096 numbers (or 1280 for a second model we cross-check against) summarizing the image's content. Think of it as a fingerprint — two photos of similar scenes (an alpine meadow; a dense urban street) get fingerprints pointing in similar directions.

We *L2-normalize* them (rescale each to length 1) so only _direction_ matters, not magnitude. "Similarity" then = the angle between two fingerprints (*cosine similarity*): small angle = visually similar. These fingerprints are the raw material; everything downstream is geometry on them.""",
# 4
"""🌊🏝️ *The key mental model: continuum vs archipelago (4/15)*
Two ways the 7.2M fingerprints could sit in their high-dimensional space:
• *Archipelago* — distinct islands separated by empty water → real, discrete landscape types.
• *Continuum* — one connected landmass with gradients (urban → suburban → farmland → forest → alpine), no natural coastlines.

If it's an archipelago, clusters are meaningful. If it's a continuum, any "clusters" are arbitrary slices of a gradient — like dividing a rainbow into exactly 7 colors. *Nearly every validity check below is secretly a test of which picture is true.* (Preview: the data says _mostly continuum_ — and that's a real, defensible finding, not a failure.)""",
# 5
"""🔧 *The pipeline, end to end (5/15)*
1. *Manifest* — map all 7.2M image IDs to Swiss coordinates.
2. *Normalize* — L2-normalize the embeddings.
3. *(Diagnostic) dimensionality reduction* — PCA/UMAP, used _only_ as comparison baselines, never as the answer.
4. *kNN* — for each image, find its k most-similar images (k = 50/100/200).
5. *Graph* — turn that into a network; the strongest variant (SNN-Jaccard) links two images when they _share many neighbors_ (robust to noise).
6. *Leiden* — community detection on the graph (the reported clustering).
7. *Steps 7–14* — robustness, topology, density, spatial, external, and negative-control checks.

*Key decision:* the canonical analysis runs on the *raw* 4096/1280-D fingerprints — no compression — because compression can both invent and destroy structure. PCA/UMAP are kept only as sanity baselines.""",
# 6
"""🕸️ *How the main clustering works — Leiden (6/15)*
*Leiden* finds _communities_ in the kNN graph: groups more densely interconnected with each other than you'd expect by chance (the "modularity" idea). It's fast, standard, and gives the partition we report and interpret.

But — crucially — Leiden is treated as _one lens, not the truth_. "Maximize internal density" is just one definition of "cluster," and a graph can be carved into communities even when the underlying space is a smooth continuum. So we never trust Leiden alone; we ask whether genuinely _different_ definitions of "cluster" recover the same groups.""",
# 7
"""🔺 *Why four different clustering philosophies (7/15)*
A group is only believable if _different inductive biases_ agree on it. We run four co-equal paradigms:
• *Leiden* (graph) — dense regions of the network.
• *HDBSCAN* (density) — clumps in space; can label sparse points as "noise."
• *spherical k-means* (centroid) — nearest-center assignment.
• *soft mixture* (probabilistic) — gives each point _membership probabilities_; a 50/50 point is a _measured transition_, not an error.

*Disagreement is information, not noise.* If Leiden says "cluster" but HDBSCAN says "noise," that group is graph-connected but not density-coherent → a fragile gradient slice, not a real type. Where all four agree are the strongest candidates.""",
# 8
"""📐 *Validity check 1 — intrinsic dimension (8/15)*
The fingerprints live in 4096-D space but don't fill it — they lie on a thin, curved surface inside it, like a crumpled sheet of paper (2-D) floating in a 3-D room. The *intrinsic dimension* measures the sheet, not the room.

We estimate it with *TwoNN*: for each point, compare the distance to its 1st vs 2nd nearest neighbor; that ratio's distribution pins down the true dimensionality. Result: *~12–14 dimensions* (out of 4096), computed on all 7.2M points.

_Why it matters:_ a genuinely low-dimensional, smoothly-varying manifold is exactly what a _continuum_ looks like. This is one of the cleanest, most solid facts in the study. (Caveat handled: many photos are near-duplicate frames; those are masked so they can't fake a tiny dimension.)""",
# 9
"""🎲 *Validity check 2 — stability under perturbation (9/15)*
If a partition is real, small changes shouldn't scramble it. We re-run Leiden while varying: the random *seed*, the neighbor count *k*, the *graph* type, and the *resolution* (granularity knob).

We measure agreement between runs with *ARI* (Adjusted Rand Index): *1.0* = identical partitions, *0* = no better than chance, and it's _corrected_ so accidental overlap can't fool you.

Result: *seed*-stable (~0.80) but only weakly *k*/*graph*-stable (~0.45–0.59). Translation: the broad strokes reproduce, but exact boundaries shift when you change the lens — again consistent with slicing a continuum rather than tracing real coastlines.""",
# 10
"""🔬 *Validity check 3 — is the space lumpy or smooth? (10/15)*
Three independent probes:
• *Dip test* — does a 1-D distribution (here, nearest-neighbor distances) have one hump (smooth) or several (lumpy)? _Subtlety:_ at n=7.2M the "p-value" is meaningless (any microscopic wiggle reads as "significant"); what matters is the _effect size_ (the dip statistic), which is tiny → smooth.
• *Gap statistic* — compares how tight the real clusters are vs clusters fit to _structureless random_ data at the same K. A small gap means your "clusters" are no tighter than carving up noise → continuum.
• *Persistent homology (H0)* — the most elegant one; next message.""",
# 11
"""🌊 *Validity check 3b — persistent homology, intuitively (11/15)*
Imagine slowly _flooding_ the space and watching land merge. Start with every point its own tiny island; as the "water distance" rises, nearby points connect into bigger landmasses. Record the distance at which each merge happens (a "death time").
• If a few big islands stay separate over a _wide_ range of water levels before finally merging → *archipelago* (real clusters).
• If everything merges _smoothly and continuously_ → *continuum*.

We summarize this as a "gap ratio": large = lumpy, ~0 = smooth. Computed on all 7.2M points, no shortcuts. After fixing a bug (next message), the result is gap ≈ *0.03* → *strongly continuum*.""",
# 12
"""🛠️ *We just audited & fixed the validity checks (12/15)*
A self-audit caught 7 issues (all now fixed and re-running). The two highest-impact:

• *F1 (a real bug):* the topology step had to "bridge" a few disconnected specks with artificial long edges so the math could run — but those fake edges _became_ the single biggest "gap," making the data falsely look like an *archipelago*. Removing them flips the verdict to *continuum* (gap 21.8 → 0.03). The bug was pushing the conclusion the _wrong way_.

• *F3 (a stale-file bug):* one model's external-validation table was silently left over from an _older_ run with a different number of clusters, so each cluster got another cluster's profile. Now guarded so it cannot happen silently.""",
# 13
"""🛠️ *Audit findings, part 2 (13/15)*
• *F2 — "1 signature" wasn't a real count.* It came from three round-number thresholds (all 0.5) interacting; nudge them and the count moves. Fix: report a _sensitivity curve_ (count vs threshold), not a fragile integer. Honest message: _almost no_ cluster survives a genuinely different method → continuum.
• *F4 — "0% ambiguous" was a high-dimensional illusion.* In very high dimensions the probabilistic model becomes _automatically overconfident_, reporting near-zero ambiguity regardless of reality. A properly calibrated version shows ~*90–95%* of points sit in transition zones. (You saw this live: raw 0.0% vs calibrated 89.8%.)
• *F5/F6* — fixed a consensus number that blended incomparable clusterings, and a misread statistical test. *F7* — minor hygiene.

_Theme:_ none of these change the _story_; they remove over-precise or backwards numbers so the evidence is stated honestly.""",
# 14
"""⚠️ *Assumptions — and where they could break (14/15)*
• *Embeddings capture landscape, not artifacts.* If DINOv3 mostly encoded camera/season/lighting, "clusters" would be capture confounds. → tested by _nuisance controls_ (is a cluster explained by source/camera/month? Answer: no — agreement ≈ 0.006, i.e. none).
• *Cosine geometry is meaningful* for these fingerprints — standard for this model family.
• *The kNN graph faithfully captures the manifold* → checked via recall of the fast approximate index vs exact neighbors.
• *Mapillary coverage is road-biased* (where vehicles drove ≠ where landscape is). This is _assumed and corrected for_ — the downstream model must beat a "where cars drive" baseline.
• *The external STL typology is a fair (if imperfect) reference* — used for chance-corrected enrichment, never as ground truth.""",
# 15
"""✅ *The bottom line (15/15)*
Multiple _independent, soundly-computed_ signals agree:
• The data is a *low-dimensional (~13-D) continuum*, not an archipelago.
• Leiden communities are *seed-stable but boundary-unstable* — gradient slices: reproducible in broad strokes, fuzzy at the edges.
• *~95% of points sit in transition zones*; HDBSCAN calls most of the space "noise" (no dense clumps).
• The two vision models do *not* agree on specific candidate clusters (overlap ≈ 0) → candidates are model-specific, not an intrinsic property of Switzerland.

*Verdict:* DINOv3 landscape structure is a *low-dimensional continuum*; "signatures" are best described as _modes within a gradient_, and the count of _robustly discrete_ ones is essentially zero (threshold-dependent). A clean, honest, defensible result — and now what the corrected pipeline reports. 🧭

_End of primer — questions welcome when you're back at a keyboard._""",
]


def post(text):
    data = json.dumps({"text": text}).encode()
    req = urllib.request.Request(URL, data=data,
                                 headers={"Content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.status


for i, m in enumerate(MESSAGES, 1):
    try:
        s = post(m)
        print(f"sent {i}/{len(MESSAGES)} -> HTTP {s}")
    except Exception as e:
        print(f"FAILED {i}/{len(MESSAGES)}: {e}")
    time.sleep(1.2)
print("done")
