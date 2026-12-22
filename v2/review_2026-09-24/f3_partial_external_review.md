# F3-L partial iso directions: independent-image review (provisional)

**Status.** The iso numerical discovery wrote axis arrays but failed while
serializing its report. The first eight directions have passing rounded
numerical progress lines, but no completed fit receipt. This review does not
admit axes or names. It evaluates unused photographs from the corrected
caption cache while the official rerun waits behind full-corpus geometry.

**Population and method.** The external panel has 20,146 exact manifest UIDs
outside both the 1,000,000-row F3-L selector and the previous 35,825-image
review panel. All 20,146 have valid coordinates and finite iso scores. The
source mix is Google 9,475, Apple 4,650, Mapillary sequence 2,884,
Mapillary pano CH 1,841, Mapillary pano 645, Flickr 492, Commons 141 and
Mapillary expansion 18. Corrected caption counts are Gemma4 19,763, Molmo2
20,146, Gemma4-26B 18,863 and Qwen 20,143. The frozen sixteen probes use
scene weights and source-centred correlations. Source-specific coefficients
require at least 30 present and 30 absent captions. The photographic gallery
has 160 slots, 108 unique canonical archive crops and zero cache-byte
mismatches; each direction has four examples in each of five score bands.
Extremes are illustration, not population estimates. Some selected extreme
bands are source-skewed.

| Direction (0-based) | External captions and photographs | Reading at this stage |
|---|---|---|
| 0 | Forest +0.323 Gemma4 / +0.473 Molmo2; positive extreme has wooded scenes. Negative extreme is night driving, including enclosed road. | Woodland signal entangled with dark-road visibility. |
| 1 | Tunnel −0.307 / −0.313. All four negative extremes show tunnels or enclosed passages; positive extremes show bright open roads. | Strong enclosure/visibility contrast; **not an admitted landscape axis**. |
| 2 | Building −0.312 / −0.422. Negative extremes are town streets; positive extremes are night/dark road images. | Built-scene signal with a dark-visibility pole. |
| 3 | Tree −0.216 / −0.341; forest −0.279 / −0.399. Negative extremes are woodlands; positive extremes snow-covered open mountain/ski scenes. | Woodland versus snow/open alpine scene, with seasonal and elevation mixing. |
| 4 | Snow −0.347 / −0.435; negative extremes snowy open slopes, positive extremes leafy wooded roads. | Snow/open terrain versus canopy, jointly seasonal and geographic. |
| 5 | Snow +0.381 / +0.486; negative extremes green, cloudy field roads, positive extremes snow-covered peaks. | Strong mountain/snow versus green lowland appearance, not yet separable into terrain and season. |
| 6 | Tunnel +0.163 / +0.162. Positive extremes are four tunnel interiors; negative extremes mostly night driving. | Enclosed road versus dark road; **not an admitted landscape axis**. |
| 7 | Snow −0.367 / −0.472. Negative extremes snowy ski terrain; positive extremes include a house, an interior and dense greenery. | Mixed snow/scene contrast, no single defensible bipolar landscape description yet. |

The quoted coefficients are for the external panel, within capture source,
Gemma4 then Molmo2, and are descriptive caption associations. Tunnel on
direction 1 retains its negative sign within Apple (−0.407/−0.407), Google
(−0.246/−0.280) and Mapillary sequence (−0.368/−0.364). Forest on direction
0 is positive within those sources; buildings on direction 2 are negative.
Snow on directions 4, 5 and 7 has the expected sign within most supported
sources, including Apple, Google and Mapillary sequence. Source consistency
does not distinguish elevation from season, and no identical-view matcher was
used. Night associations weakened on the external panel, so their magnitude
is less stable than tunnel, forest or snow.

**Consequence.** Removing capture-consistent and mixed regional atoms from the
ViT-L anchor has not made the first eight shared directions uniformly about
landscape. This is not a failure of the photographs or of the cross-backbone
fit. Unfiltered AIM/V-JEPA2 peer views and whitening are plausible ways to
retain shared nuisance directions, while weak/uncertain regional atoms remain
in iso; this preview does not identify which mechanism produced each axis.
The full-reconstruction and landscape-only F3-L controls, complete numerical
reports and official photographs must be compared. Directions can be kept
as landscape, appearance, enclosed-road/capture or unresolved descriptions
after that comparison; neither all-axis purity nor automatic image rejection
is justified by the present evidence.

**Regional-atom trace.** All 64 external extreme-image uses across the eight
directions have an exact decoder-score decomposition; they represent 60
unique photographs. The minimum cosine between reconstructed and stored iso
vectors is 0.999999974, maximum score difference is 0.0000208 (float16
storage), and maximum pole-sum error is 1.1×10⁻¹⁶. For direction 1's
open-road minus tunnel contrast, 0.3183 of the 0.3346 score difference comes
from the **landscape-consistent** atom tier; only 0.0160 comes from the weak
or uncertain tier. Direction 6's tunnel-versus-night contrast likewise has
0.2022 of 0.2643 from the landscape-consistent tier. Removed capture and
mixed atoms contribute zero by construction. These signed values include
per-image normalization and the fitted mean; they are score arithmetic on
eight selected extremes per direction, not a corpus-wide attribution.

Direction 1's leading difference atoms include 743 and 2966, both labelled
landscape-consistent despite measured caption associations with tunnel and
ceiling. Their geographic agreement medians are 0.816 and 0.825. Atoms 1966
and 1958 also contribute strongly and carry tunnel-related Molmo2 terms;
atom 3558 carries night/headlight/tunnel terms. The original capture-term
lexicon contains dashboard but not tunnel, night or ceiling, so its capture
share is zero for these examples. The tier's numerical geographic, place and
source evidence remains valid **as measured**. The new photographs show
that this evidence does not guarantee landscape meaning: tunnels can be
geographically patterned and reproduced across sources. The category was
never an exhaustive semantic label, and using it as a purity mask was too
strong an interpretation. Inspect these atoms' localized exemplar regions
and compare rec/iso/lo fits before changing any dictionary mask.

The existing two-example-per-atom gallery was then checked for the four
largest tunnel-direction contributors. Atom 743 shows a tunnel approach and
an interior; atom 2966 shows two interiors, one with bicycle foreground;
atom 1958 shows two dark road tunnels. Atom 1966 shows a tunnel wall and a
natural cave. That last pair warns against a blunt atom blacklist: one atom
can describe both enclosed infrastructure and natural rock. These examples
support the specific counterexample, not the frequency of each meaning over
all firings. The inspectable review pages are
`global_atom_landscape_20260923/review/pages/0011.html` (743), `0030.html`
(1958/1966) and `0046.html` (2966); selected rows and UIDs are in
`review/selected.parquet`.

Artifacts: `graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/partial_caption_preview/`,
`partial_external_caption_preview/`, `partial_external_source_diagnostic/`
and `partial_external_photographs/index.html` under the same iso directory.
The exact decomposition is `partial_external_atom_trace/report.json` there.
