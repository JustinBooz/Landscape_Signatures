# CLIP-bridge comparator (dino.txt) — pre-registration (v0.1, 2026-08-27)

**Registered BEFORE any bridge computation. User-approved design 2026-08-27 ("Let's go")
following the discussion of DINO.txt/Talk2DINO options.**

## Object and role
A patch-level text-alignment comparator for the element (SAE-atom) language bindings.
**Comparator, never source of truth**: the bridge carries CLIP-style web-alt-text priors
(touristic vocabulary, aesthetic framing, English dominance) — the exact prior family
the Ø discipline excludes. Its role mirrors AIM/V-JEPA2 for geometry: independent,
differently-biased corroboration. The certified Ø-caption chain REMAINS the primary
naming channel; cross-channel agreement is a per-element BADGE (never filter).

## Instrument
`dinov3_vitl16` + its released dino.txt text tower, used AS RELEASED (no fine-tuning,
no re-alignment — an off-the-shelf second instrument). Scale note, registered: our
atoms live in 7B space; ViT-L↔7B correspondence runs through FRAMES AND PATCHES
(same pixels, both models' patch maps), never through embedding-space identity. The
transfer is characterized, not assumed.

## Design rules (the load-bearing ones)
1. **Fixed dictionary.** The existing certified SAE dictionaries are never refit or
   modified; the bridge ANNOTATES atoms. (Varying only the language channel makes
   disagreement attributable.)
2. **Measured vocabulary only.** Bridge queries = the measured corpus term inventory
   (caption term cache + per-atom/axis T1/T2 concepts), embedded by the dino.txt text
   tower. No open-web vocabulary in the primary. (A query list of measured terms is
   not elicitation instruction; recorded verbatim regardless.)
3. **Pilot scope** = the 55,971 caption frames (both language channels exist there);
   full-corpus patch work waits on the patch-sidecar backfill and is out of scope.
4. Per atom: bridge concept ranking = similarity of the text-tower term embeddings to
   the atom's top-activating patch/frame features (ViT-L features of the same pixels,
   localized where the atom's 7B patch support localizes; frame-level fallback where
   patch support is unavailable).
5. **Agreement statistic**: overlap@10 and rank correlation between the bridge ranking
   and the certified caption-channel ranking, per element; distribution published;
   disagreements listed as findings, never reconciled silently.

## Certification (before real annotation)
Ground-truth-anchored battery, no synthetic needed:
- **Geodata-grounded positives**: on frames with external ground truth the bridge must
  rank the grounded term highly — tunnel frames (Control-C TLM ground truth) → "tunnel";
  in_forest frames (geodata) → "forest"; lake-adjacent → "lake". Gate: median rank of
  the grounded term within top-5 of the measured vocabulary on its ground-truth frames.
- **Decoy-vocabulary null**: term↔atom assignments shuffled within frequency deciles;
  real assignments must beat the 95th null quantile (house pattern).
- Marker-gated (`DINOTXT_BRIDGE_CERTIFIED.marker`, sha-pinned); annotation refuses
  without it.

## Annex arms (reported, non-gating)
(a) open-vocabulary exploration (what does the web prior call our elements — a
characterization of the PRIOR as much as of the elements); (b) an independent
CLIP-space dictionary fit at matched budget (tests representation-boundness of the
element inventory). Both clearly annexed.

## Relation to SLFM
The SLFM language tower is the in-house successor: the same alignment trained on OUR
Ø corpus, inheriting the no-prompt discipline. This pilot is its registered baseline.

## Sequencing
GPU work slots AFTER the match stage + confirm-chain GPU steps drain (no new
contention); ViT-L inference is light (fits either GPU beside nothing).

## Deviation annex (dated; appended, never edited above)

**2026-09-02 — post-audit rewrite of `graph_pipeline/dinotxt_bridge.py`.** The
2026-09-01 run is VOID (`outputs_v2_7b/dinotxt_bridge/VOID_index_bug_2026-09-02/`):
it indexed the manifest by *position in the anchor sample* instead of by manifest row,
so every pole embedded the same random frames; it ran uncertified (no marker); it read
the RAW backbone patch tokens (not the text-aligned head tokens); and it counted "hits"
against a fixed 0.15 cosine that sits below the instrument's noise floor (0.17–0.20).
Recorded deviations of the rewrite, each stated against the registered text:

1. **Certification ground truth (replaces the "geodata-grounded positives" gate).**
   User directive 2026-09-01: validate ONLY through the content of photographs; no
   geodata/location proxies. Ground truth = the caption channel: a frame is positive for
   a term if ANY caption model named it (no lineage-unanimity filter — user directive
   "use all terms from all models"). 24 test terms drawn frequency-spread from terms with
   ≥120 positive frames; 240 positives + 240 negatives per term. Statistic = frame-level
   AUC of cos(term, frame) (2048-d global). Gates: median AUC > 0.65; ≥75 % of terms
   with AUC > 0.55; ≥12 terms tested. Patch-max AUC is reported alongside, non-gating.
   The decoy-vocabulary null is not run at certification (the contrastive statistic in
   §3 below carries its own null).
2. **Image path aligned to Meta's reference notebook (user: "align to their choice").**
   ImageNet normalisation; the canonical 518 crop is bicubic-stretched to the next
   multiple of 16 (528 → 33×33 = 1,089 patches); 80 CLIP templates averaged (encode →
   normalise → mean → normalise). ONE stated deviation from the notebook: patch features
   are the **2nd** return of `encode_image_with_patch_tokens` (head patch tokens, 1024-d,
   the text-aligned space; verified `global[1024:] == mean(2nd return)`), where the
   notebook's cell 4 unpacks the 3rd (raw backbone tokens). Chosen TOWARD the model's own
   training geometry; the text side uses the matching second half of the 2048-d text
   embedding.
3. **Statistic.** Frame level: contrastive score = cos(term, mean pole frame) − the
   same for the opposite pole. Patch level: Welch z of the per-frame max-patch cosine,
   pole vs opposite pole. No fixed cosine threshold anywhere.
4. **Scope.** Poles = top/bottom decile of the **55,971 caption frames** (rule 3 pilot
   scope) scored on the K=30 registered 7B axes — the SAME frames and decile the caption
   channel's concepts use (`legc_axis_concepts.py`), so the comparison is frame-identical.
   500 frames embedded per pole, read from the s30 strict extraction on disk (tar fallback
   only for absent files, counted). Objects annotated = the **axes** (the caption channel's
   certified rankings exist per axis); per-ATOM annotation (rule 4) waits on the patch
   sidecar backfill and is out of scope for this run.
5. **Rule 5 statistics** emitted per axis-pole: overlap@10 (and @15), Spearman ρ between
   the caption channel's T1 Z and the bridge contrastive score over the T1 terms in the
   bridge vocabulary, plus the full per-term score table (`axis_term_scores.parquet`).
6. **Self-checks.** Annotation refuses without a valid sha-pinned marker (rc 2); each axis
   refuses if the embedded pole frames do not separate by ≥1 sd in axis-score units (the
   09-01 failure mode); rc 3 if any axis is skipped. Word→patch index
   (`axis_patch_index.parquet`) gives pixel centres in the 518 frame for the top
   contrastive terms — linkage to 7B SAE atoms runs through image coordinates only.
7. **Vocabulary groundedness** (non-visual measured terms such as *grandeur, europe,
   watermark, json*) is CHARACTERIZED in the outputs, never filtered.

### Deviation annex 2 — F16 caption-image repair and re-certification (2026-09-04)
Audit F16 found that the caption-campaign JPEGs for 88.0 % of mapillary_expansion and 38.3 % of mapillary_sequence caption
frames were sibling processing versions of the corpus member (first-wins tar glob in the 08-13 extraction; grey-level |diff|
median ≈ 5, p90 ≈ 19). Route (a) per the user: the 12,543 affected JPEGs were replaced by the exact canonical member bytes
(`scripts/one_off/f16_repair_caption_images.py`, resolver `graph_pipeline/corpus_tars.py`; old files in `images_VOID_F16/`),
and `certify` was re-run UNCHANGED on the repaired images (module sha unchanged, 5d6f068d…). Result vs the 2026-09-02
certification: **median frame AUC 0.7706 → 0.7753, 75 % of terms > 0.55 in both, same 24 terms, all three gates PASS**;
per-term ΔAUC median −0.0004 (min −0.0062 `yellow dashed line`, max +0.1089 `mini`). Accepted: the photograph-content
certification is insensitive to the sibling-pixel defect; the existing captions stand (route (b) not warranted).
`annotate` re-run on the repaired images for pixel consistency of the delivered axis annotations. Outputs of the 09-02 run
kept under `dinotxt_bridge/PRE_F16_2026-09-02/`; comparison `f16_certification_comparison.json`.

### Deviation annex 3 — the atom pass, full-corpus frame level (2026-09-06 ~22:50; user ruling ~21:30 "Approved, let's do it")

Rule 4 (per-atom annotation) was registered at pilot scope (rule 3: the 55,971 caption frames) with the
full-corpus extension waiting on the patch-sidecar backfill. The backfill has landed: the ViT-L stream is
corpus-wide and certified, and its DINO.txt GLOBAL vector exists for every one of the 16,576,564 rows
(`outputs_v2_vitl/cls_gather/global_by_7b_row.f16.mmap`, keyed by 7B row). The atom pass therefore runs
**frame-level over the full corpus** (`graph_pipeline/s42_dinotxt_atom_pass.py`):

- **Fixed dictionary (rule 1):** the certified 7B CLS dictionary (m 32768 / k 64), never refit; its
  selector-kept codes define each atom's ON set = its top-1,000 frames by code value (atoms with fewer
  than 100 kept firing frames untested; "powered" = ≥ 1,000, the s39 rule).
- **Atom direction** = mean of the ON set's L2-normed global vectors minus the corpus mean over a seeded
  300,000-frame kept sample. **Statistic** = the certified s38c covariance-weighted correlation
  (Amendment 3b of the environment-axes registration): corr(t, a) = tᵀΣa / √(tᵀΣt · aᵀΣa), Σ the centred
  image covariance (rank 512) of the same sample, z against 500 random directions in Σ (hub-corrected);
  significant at corr ≥ 0.3 and z ≥ 3; top-5 by z reported.
- **Measured vocabulary only (rule 2):** the 11,571-term inventory embedded by the released text tower
  (`region_terms/vocabulary.parquet`, `text_full_matrix.npy`). Ø: no prompts; terms verbatim; static audit.
- **Agreement (rule 5):** overlap@10 and Spearman ρ against the certified caption channel A per atom
  (`regional_atoms/terms.parquet`), published as distributions; **decoy null** = channel-A term lists
  shuffled across atoms within deciles of atom firing frequency (500 draws); `beats_null` = above the
  atom's 95th null quantile. Disagreements are listed, never reconciled.
- **Statistic (amended 23:10 after the first battery):** the bridge's own frame-level CONTRAST, d_t = cos(t, mean ON
  frame) − cos(t, corpus reference), ranked by the hub-corrected z_t = d_t / sd_null_t(N) — the per-term spread of d_t over
  random kept frame sets of the same size (200 sets at 100 and 1,000 frames; 1/√N scaling, measured ratio 3.28 vs 3.16);
  significant at z ≥ 3. The covariance-weighted correlation of the environment-axes frames was tried first and does not
  transfer to set means (planted terms ranked in the thousands) — recorded, not used.
- **Certification (photograph content only, 2026-09-01 directive):** the instrument is the certified bridge's (marker
  required). The atom-pass battery gates the CODE PATH and the NULL: (A) 24 planted pseudo-atoms whose ON set = the 1,000
  caption frames with the highest cos to a term rank that term first; (B) over 200 random 1,000-frame kept sets ≤ 1 % of
  (set, term) pairs reach z ≥ 3. The resolving power at atom level is CHARACTERISED, never gated: ANY-lineage pseudo-atoms
  (ON = frames where any lineage named the term, OFF = none), per-term AUC and the term's rank under z_t, for the bridge's
  registered draw and a specific draw (120 frames .. 10 % of the caption frames) — on the specific draw the first run gave
  median AUC 0.60, 67 % of terms above 0.55, planted-term rank median ≈ 1,900 (12 % top-10; concrete terms resolve —
  glaciation 0.96, driver 0.88, bollard rank 1 — abstract and extraction-junk entries do not). Marker
  `DINOTXT_ATOM_PASS_CERTIFIED.marker`, sha-pinned; `run` refuses without it and without the bridge marker.
- **Role:** the fourth naming route for the 414 zone-specific atoms (beside exemplar montages, the ViT-L
  arm and the targeted caption pass); a bridge reading is an annotation, never a name on its own.
Outputs: `outputs_v2_7b/interrogation/dinotxt_atom_pass/`.
