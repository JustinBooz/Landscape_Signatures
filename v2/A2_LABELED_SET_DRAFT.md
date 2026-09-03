# A2 collapse instrument — MEASURED merge structure (DRAFT v0.3, 2026-08-26)

**STATUS: AWAITING USER SIGN-OFF on the measurement design. Supersedes v0.1/v0.2,
which hand-labeled must/must-not-merge pairs — user rejection 2026-08-26: that set up
another GATE against invented labels instead of DISCOVERING the strongest
associations, and asserted VLM legibility from the armchair. In v0.3 no pair carries
a hand-assigned truth label; interchangeability is MEASURED from the corpus, the
measured structure is itself a reported finding, and the embedder is selected by
fidelity to it.**

## 1 — Candidate pairs (inputs to measurement, NOT labels)
Union of: (a) the ~60 curated pairs from v0.2 (now stripped of their tier labels —
they only nominate what to measure); (b) top-200 co-occurring term pairs from the
caption term cache; (c) top-200 nearest-neighbor pairs in the incumbent embedding
space (candidate-generation only — recorded so the winner is never graded on pairs
only it proposed); (d) the multilingual gloss pairs (Fachwerk ~ half-timbered house,
bisse ~ irrigation channel, ...), measured like every other pair where corpus data
allows.

## 2 — Interchangeability measurement (per pair, three independent channels)
1. **Cross-model swap rate (purely linguistic, no embeddings):** over frames where
   family i's caption contains term A, how often does family j's caption of the SAME
   frame contain term B — normalized PMI-style against base rates, all ordered family
   pairs, lineage-aware. High swap = one concept, two names. Low swap despite both
   terms being common = two concepts the models keep apart.
2. **Frame-population separation:** the frames captioned A vs the frames captioned B
   — do they differ as populations? Tested on GEODATA/external evidence first
   (fully independent of both language and embeddings: e.g. lake vs reservoir
   against TLM water-body class — Switzerland has literal Stausee ground truth;
   pasture vs meadow against land-use), with embedding-space separation (7B, spatial-
   block permutation null) as the supporting channel, stated as such.
3. **Within-model consistency:** does the same family apply A and B to visually
   near-duplicate frames interchangeably (same-scene different-frame pairs), or
   consistently pick one?
Output per pair: an interchangeability score with its three channel readings and a
spatial-block null — **published as the finding** ("the VLMs treat lake/reservoir as
one concept; hedge/shrub as two"), whatever it says about my prior guesses.

## 3 — Embedder selection (fidelity to the measured structure)
- Candidates unchanged (MiniLM, multilingual-e5-large, KaLM-Embedding-Gemma3-12B,
  Qwen3-Embedding-8B, Qwen3-Embedding-4B, Harrier-OSS-v1), revision-pinned;
  carrier-phrase ablation unchanged; decoy-bracket linkage benchmark unchanged.
- **Selection statistic: rank correlation between each candidate's pair cosine and
  the MEASURED interchangeability score across all measured pairs** (plus linkage
  performance). No AUC against hand labels anywhere.
- **Merge threshold calibrated from the measured structure**, not chosen: set where
  the measured-interchangeable population merges and the measured-distinct
  population stays apart; the overlap zone is reported as the instrument's gray
  band, with pairs in it flagged in every downstream consensus rather than forced
  either way.

## 4 — What remains for sign-off
(i) this measurement design; (ii) the candidate-pair sources in §1; (iii) the
multilingual gloss list (the one place hand judgment remains, since EN-dominant
corpus data may not reach them — glosses that fail measurement fall back to
reported-only). Compute: hours of CPU on the existing term cache + sidecars;
no new campaign, no new GPU work.

## 5 — Multilingual generalizability (USER CONDITION OF APPROVAL, 2026-08-26 — binding)
Approved by the user conditional on generalizability beyond English; these clauses
implement the condition:
1. **Candidate pairs cross languages**: cross-language nearest-neighbor pairs in the
   candidate embedding spaces are generated alongside same-language ones; the gloss
   list (Fachwerk~half-timbered house, bisse~irrigation channel, ...) enters as
   candidates like any pair.
2. **The swap-rate channel is cross-language by construction**: a frame captioned in
   DE by one family has three same-frame EN counterparts — measured coverage 1,919
   non-EN captions (0.86%; gemma families only; molmo2/qwen35 caption EN-only), so
   per-pair n is REPORTED and thin pairs fall to the other channels, never silently
   scored.
3. **The grounding channel is language-neutral** (geodata/TLM/land-use knows no
   language) and is the primary channel for any cross-language pair with enough
   frames — loanwords inside EN captions (chalet, alp, ...) are fully measurable
   this way regardless of caption language.
4. **Carrier-phrase ablation runs per language**: "a photo showing {term}" / "ein
   Foto zeigt {term}" / "une photo montrant {term}" / "una foto che mostra {term}",
   each term tested under its own language's carrier + bare.
5. **Embedder fidelity is reported overall AND per language class** (EN-EN,
   cross-language, loanword); a winner that degrades on the non-EN classes is
   flagged, and a per-role split pin remains permitted if the classes cleanly split.
6. Glosses unmeasurable at corpus n fall back to reported-only — never silently
   assumed merged or distinct.

**STATUS: APPROVED (user, 2026-08-26, with the above condition folded in). The
measurement instrument builds next; battery-certified before real-data use per house
pattern.**
