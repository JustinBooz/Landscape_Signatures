# v2 region ↔ term scoring — pre-registration (v0.1, 2026-09-02)

**Status: REGISTERED 2026-09-02 19:20 (user answered §9 Q1–Q4; decisions recorded there). The
battery (§7) runs BEFORE any real-data use; forced amendments land as dated edits BEFORE first
use.** Registration 3 of the patch downstream chain (`v2/patch_stream_prereg.md` §7.3).
Requires `PATCH_STREAM_CERTIFIED.marker`, `REGION_AXES_DONE.marker` (reg. 1),
`REGION_SAE_DONE.marker` (reg. 2), `DINOTXT_BRIDGE_CERTIFIED.marker`. **Ø discipline: no
prompts anywhere; labels are measured terms verbatim; nothing here generates a name.**

## 1. Object
The language channel of the element record: for every region atom (reg. 2) and every region
axis pole (reg. 1), a ranked list of MEASURED terms from TWO independent channels, their
agreement, and where in the image the term lives. Disagreements between channels are findings
(the bridge carries web-alt-text priors; the captions carry the Ø corpus) — never reconciled
silently, never used to filter.

## 2. Vocabulary (one list, both channels)
The measured corpus term inventory (`v2_data/curation/a2_vocab_inventory.json`): ALL terms from
ALL caption models (user directive 2026-09-01), single- and multi-word (the text tower encodes
phrases), with a frequency floor of ≥ 50 caption frames — the PRIMARY list; the bridge's
certified top-400 single-word list is carried as a REPORTED subset (user decision Q1: both).
Recorded verbatim with its count table. Nothing is added from outside the corpus. (Measured
2026-09-02 20:00 from `caption_terms_cache.parquet`: 55,971 frames × 4 models, 365,212 distinct terms, **11,571 at the
≥ 50-frame floor** (7,015 multi-word) — the earlier "~1–2k" was an estimate. Caption-scaffolding terms (e.g.
"json", "label", "indicate") are IN the list by the rule; the contrastive statistic leaves them unenriched.)

## 3. Channel A — caption terms localized through atoms and axes (Ø captions)
On the 55,971 caption frames (the frames where captions exist), using the corpus region codes /
axis scores of those frames:
- **Atom ↔ term association:** for each region atom, term enrichment among frames where the
  atom fires (frame-max activation > 0; weighted by activation) vs frames where it does not —
  Fightin'-Words log-odds with an informative Dirichlet prior (the `pole_terms.py`
  contrastive-salience instrument), z-scored, against a **5 km-block-shuffle null** (frames'
  atom activations permuted by block), BH-FDR at q = 0.05 per atom; ranked by z.
- **Axis pole ↔ term:** same statistic, frames = top vs bottom decile of the frame-mean axis
  score (both variants, raw + cell-centered; sign = pole).
- **Localization (user decision Q2: both):** (i) INHERITED — a term's within-image position for
  an atom = the atom's firing-cell distribution on the term's frames (8×8 heat map + the
  position R² from reg. 2), labelled inherited (captions do not localize); (ii) DIRECT — a
  term ↔ cell statistic: per term, the per-cell mean region-axis score profile (and per-cell
  atom-firing rate) on the term's frames vs the block-shuffle null → an 8×8 map of where the
  term's frames differ from non-term frames. (i) and (ii) are compared per term (reported).

## 4. Channel B — DINO.txt patch terms (the certified bridge, region resolution)
The bridge's text tower embeds the §2 vocabulary (Meta template averaging, `embed_texts`);
region tokens are already in the bridge's aligned patch space, so **region × term similarity =
normalized region token · T_patch[term]**, corpus-wide (1.06B regions × V terms, streamed):
- **Per atom:** the term ranking of the atom's activation-weighted mean region token over its
  top-activating regions (corpus-wide, not caption frames only) + the mean term-similarity
  profile of those regions; **per axis pole:** the term ranking of the pole's top-decile regions.
- **Per region (persisted; user decision Q3):** top-3 terms (int16 index + fp16 similarity;
  ~13 GB) so the atlas can show what the bridge calls any region.
- **Frame-level control:** the bridge's frame (CLS-side) ranking for the same frames — the
  region ranking must add localization the frame ranking lacks (reported).

## 5. Agreement (per atom / per pole; reported, badged, never filtered)
overlap@10 and Spearman rank correlation between the channel-A and channel-B term rankings
(bridge prereg rule 5); distributions published; `language_agree` badge at overlap@10 ≥ 3 AND
ρ ≥ 0.3 (user decision Q4: badge + distributions; a reporting convention, not a finding); a listed **disagreement table** (top-10 of each channel side by side) for
every atom/pole below the badge. Channel B alone can never name an element (comparator, never
source of truth); channel A alone names it with the `caption_only` mark.

## 6. Outputs (`graph_pipeline/outputs_v2_vitl/region_terms/`)
`atom_terms.parquet` / `axis_pole_terms.parquet` (per channel: ranked terms, z / similarity,
FDR q, n frames/regions; agreement + badges; disagreement tables) · `region_top3_terms` (SSD
root) · `term_localization/` heat maps · `REGION_TERMS_DONE.marker`.

## 7. Certification (battery BEFORE real data; marker-gated)
(a) **Channel A recovery:** planted term↔atom associations on synthetic caption frames (Zipf
term frequencies, block-structured frames) recovered with FDR held under the block-shuffle
null; unassociated terms stay below q; (b) **localization:** a planted atom firing in fixed
cells yields the planted heat map; (c) **channel B on region tokens:** the patch-stream
certification arm B (bridge 24-term AUC reproduced from persisted regions) is the certificate
— re-checked here at the vocabulary floor; (d) **agreement statistic:** identical rankings →
overlap 10 / ρ 1; independent rankings → overlap ≈ V·(10/V)² / ρ ≈ 0; (e) **Ø audit:** a
static check that no prompt string, generated label, or open-vocabulary list enters the
pipeline (every term traced to the inventory). Marker
`outputs_synthetic/region_terms_battery/REGION_TERMS_BATTERY_CERTIFIED.marker`.

## 8. Cost and ordering
Channel A: CPU, sparse (55,971 frames × atoms × terms). Channel B: one streamed pass over the
int8 stream, GPU matmul (1.06B × 1024 × V ≈ 1e15·V/1000 flops — minutes per 1,000 terms on the
5090; I/O-bound ~2–4 h). After registrations 1 and 2; the Element Atlas registration rewrite
follows.

## 9. Decisions (user, 2026-09-02 19:20)
- **Q1 vocabulary → both:** the ≥ 50-frame full inventory is PRIMARY; the bridge's top-400
  single-word list is a reported subset.
- **Q2 channel-A localization → both:** inherited (from atom support) AND direct (term ↔ cell
  statistic), compared per term.
- **Q3 per-region bridge terms → persist** top-3 for all regions (~13 GB).
- **Q4 agreement → badge** (overlap@10 ≥ 3 AND ρ ≥ 0.3, a reporting convention) + published
  distributions.

## Amendment 1 (2026-09-02 20:05, battery-forced, BEFORE first real-data use)
**Channel-A significance → maxT permutation (Westfall–Young), FWER α = 0.05 per condition, in
place of BH-FDR q = 0.05.** The battery showed BH on permutation p-values is infeasible: with
n_perm permutations the smallest attainable p is 1/(n_perm+1), and BH over V terms needs
p ≤ q·rank/V — at V = 11,571 (or even 400) nothing can ever reject (0/20 planted recovered).
The registered block-shuffle null was already the null of max|z| over ALL terms; used as a maxT
null it yields per-term family-wise p-values directly, controlling FWER per condition at 0.05 —
stricter than the registered FDR (FWER ≥ FDR), with the resolution guard 1/(n_perm+1) ≤ α
(n_perm = 100 ⇒ min p 0.0099). Corrected battery: 20/20 planted associations recovered, 0 false
lists over 30 atoms; localization inherited r = 1.00, direct r = 0.99; channel-B top-1 ≥ 0.95
(generator noise re-scaled to cos ≈ 0.7 — a test-construction fix); agreement identical/independent
exact; Ø audit static-clean and catches an outside-inventory term. Battery 9/9 PASS; marker
`REGION_TERMS_BATTERY_CERTIFIED.marker` (module-sha pinned).

## 10. Language
"Each element carries the measured terms two independent channels attach to it, and their
agreement." Never "the model named the element"; never a generated label.

### Amendment 2 — channel-B hygiene (2026-09-06 17:40, user ruling "Approve the hygiene re-run", DECISIONS 2026-09-06)

Channel B as first run (2026-09-06, PROVISIONAL) ranked terms by the raw cosine between the activation-weighted mean region token and the DINO.txt text vectors: uncentered (the two modalities share a large common direction, so every condition ranks the same hub terms first) and un-nulled (no bar). Amended statistic: (1) **per-modality centering** — the L2-normalised region tokens have the mean normalised token of 200,000 random fit-sample regions removed and are re-normalised; the text vectors have the vocabulary mean removed and are re-normalised (SpLiCE-style); (2) **hub-corrected reference** — for every term the mean m_t and sd s_t of its centered cosine over the same 200,000 reference regions; a condition's score per term is z = (weighted mean centered cosine − m_t) / (s_t / √n_eff), n_eff the Kish effective number of its regions; (3) **family-wise bar** — the 95th percentile of the max-|z| over terms for 100 random region sets of the condition size (2,000; the statistic is scale-free in n and the same bar is applied to smaller conditions, reported); terms at or above the bar are `sig_terms`, the ranking is by z. Per-region corpus-wide terms are the top-3 by the single-region hub-corrected z. The provisional outputs are deleted when the amended pass overwrites them; the agreement badge (channel A × B) is recomputed on the amended ranking. Battery gate (c2): with a shared hub direction added to every term and region, raw cosine fails top-1 while the amended statistic recovers the planted term as top-1 (≥ 95 %) and above the bar (≥ 90 %).

### Amendment 3 — channel-B name validation by split-half reproducibility (2026-09-15 15:30, user ruling "fix source 2", DECISIONS 2026-09-15)

The Amendment-2 significance bar is withdrawn (RESULTS §8c: it compares an atom's mean term score with RANDOM region sets of the same size; an atom's regions are selected for co-activation and are far more alike than random regions, so every term clears it). No parametric claim about the mean replaces it. The Amendment-2 RANKING (per-modality centering, hub-corrected z) is unchanged; validation is reproducibility. Instrument `graph_pipeline/s37b_channel_b_validation.py` (battery PASS 2026-09-15 15:28 before first real-data use; the run refuses without it and refuses a vocabulary-sha mismatch): per live atom (≥ 50 fit-sample regions, top 2,000 by activation, exactly the channel-B condition) the regions are split into two halves by capture sequence (source | day | camera make and model; frames without a day at frame level — the s44 key, hash-assigned), each half ranked over the full vocabulary, and the **leader statistic** = max(rank in half B of half A's top term, rank in half A of half B's top term), ranks censored at 200. **Null:** the same statistic for half A of the atom paired with half B of five random other live atoms of the same half-size stratum (eight strata); bar = the 5th percentile of the null within the stratum. **An atom's name is validated when its leader statistic is below 10 and below the bar; its validated terms are the terms in both halves' top-10 (the leaders included).** Halves under 25 regions are reported as underpowered, never validated. Reported per term: the hub rate (share of all halves in which the term is top-10), a badge on validated names and never a gate. Reported per atom: the same leader statistic between the seed-0 atom's full ranking and its co-firing partner's full ranking in seeds 1 and 2 (own top regions, same fit sample; same shuffled null). Battery: 40 planted atoms (regions = term vector + noise + a shared hub direction with term-specific loadings) validated 100 % with the planted term recovered 97.5 %; 40 null atoms validated 2.5 %; the null bar separates (planted median 0, null bar median 19). Outputs `outputs_v2_vitl/region_terms/atom_terms_channel_b_validation.parquet`, `channel_b_term_hub_rate.parquet`, `channel_b_validation_report.md`, `channel_b_validation_meta.json` (code sha, fit-codes sha, vocabulary sha, reference sha), marker `CHANNEL_B_VALIDATION_DONE.marker`. s39h reads the validated set as the certified name list; the channel-B `n_sig` / `sig_terms` columns stay unquoted.

