# Numeric low-risk reference is contaminated by capture apparatus

25 September 2026. A label-free reference of 400 valid ViT-L photographs
(50 per source, 281 code shards) was selected from zero-old-bit,
high-landscape, low-uncertain, low-tunnel frames with a fixed hash. Frozen
regional SAE codes were decoded to 1,024-D and each query cell in the three
reviewed panels was compared by exact cosine to eight distinct reference
photographs from **other** sources. No manual E/C label selected a reference
image or fitted the score. Selection, decoder/code hashes, 17,408 query
scores and per-photo results are under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/label_free_exterior_reference_probe/`.

The equal-photo exterior-cell AUC across 100 mixed photos is **0.677**:
first panel **0.661**, second **0.678**, third **0.705**. The most important
source failures are Mapillary expansion **0.415** (19 photos) and Mapillary
sequence **0.390** (16 photos). Pano and pano CH exceed 0.83, Apple is 0.893;
this source spread is incompatible with a universal exterior rescue. The
clear Mapillary sequence dashboard g9767227 has **high** reference similarity
along its bottom band (about 0.82–0.85), so a high-similarity rule would
incorrectly preserve apparatus. Other examples sometimes separate E/C,
including Flickr's enclosed-cabin g8879669 (median E 0.491, C 0.387), but
that does not fix the source-wide failures.

A fixed hash-first audit of five exact archived reference photographs per
source was rendered under `.../photo_audit/`. Apple, Commons, Flickr and
Google samples show exterior places. The Mapillary expansion sample has
visible lower vehicle hoods/dashboard strips in **four of five** photos;
Mapillary sequence has a lower vehicle band in at least one of five, and
one pano CH sample contains visible capture equipment at the lower edge.
These are direct counterexamples to calling the numerically low-risk
reference clean. The five-per-source audit is not a prevalence estimate.
Zero old bits plus favorable atom roles therefore cannot certify an
exterior exemplar pool. This unsupervised reference is rejected as a
primary mask component; a source-controlled reference variant may be
tested only as a new sensitivity, with exact-photo audit and no automatic
source-based exclusion of query images.
