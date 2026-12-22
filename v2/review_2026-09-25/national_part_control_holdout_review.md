# National part-control holdout: direct photographic reading

25 September 2026. One-reviewer direct reading of all eight exact-original
source contact sheets and their paired pinned-class-map overlays, after the
96-photo selection was frozen across all 2,028 code shards. Selection and
image-byte provenance: `graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/national_part_control_holdout/`.
The 96 photos span 86 distinct shards, twelve per source, with no overlap
with the earlier role, atom, apparatus or regional-context review sets.
Review is at 224-pixel and 8×8-cell scale; ambiguous boundaries are not
silently counted as correct. This is transfer evidence, not a national
precision or prevalence estimate.

## Apparatus candidate

The unchanged bottom-connected Car/Car Mount/Ego Vehicle rule nominates
**7 photos / 89 cells**. Six marked photos visibly contain capture
foreground: Mapillary expansion rows **11249745, 14637272, 15654764**
(bonnets), Mapillary sequence **9307794, 9911910** (bonnets), and
Mapillary pano CH **5133723** (lower-edge camera/helmet). The seventh,
Mapillary sequence **9613478**, shows ordinary parked cars in the exterior
scene. Its bottom-connected car component covers **17 nominated cells**;
those are valid exterior objects, so this is a concrete false removal.
The earlier four-shard-per-source holdout had no such observed error.
The 1,024×576 archived original was re-opened and confirms that the marked
foreground is a parked car outside the camera, not the camera vehicle;
source bytes SHA-256
`b6b935847d4edcd1d7b0c5da000f3eab01555612efa669d268a0a440db12b03b`.

Visible misses include a white hood in Mapillary pano **3132106**, a
dark lower-frame vehicle/camera foreground in pano **3165360** and pano CH
**5148554**, plus ski gear in pano CH **3771473** and Mapillary expansion
**10830714**. The exact extent and whether every bottom artifact should be
suppressed need finer review, but the rule clearly has incomplete recall.
The false parked-car photo had **zero** old capture/tunnel part bits, so
blindly adding the new cue to the old mask would create a new error. A
stricter bottom-span cutoff might avoid it but loses other true apparatus;
this post-hoc possibility is not certified here. The cue remains a review
priority or conservative sensitivity, not a primary corpus mask.

## Paved-road feasibility

The pinned imported segmenter labels **663/6,144** cells at ≥80% `Road`
pixel coverage and another **390** cells in the 20–80% mixed band. Those
are model outputs, not road truth. Many marked cells do depict carriageway,
especially the Google and Mapillary road views, but the taxonomy is not
specific to **paved road surface**: Apple **6940849** includes a residential
forecourt and **7118752** a gravel parking area; Apple **7157540** is a
tunnel interior whose road floor would already be removed with the scene.
Most sharply, Commons **8728635** is an alpine snow/rock view yet receives
**four road-dominant cells** on dark rock.
The 1,280×611 archived original confirms exposed rock and glacier, not
pavement (source bytes SHA-256
`f2888475f2d023e1d6c134ec3a5ea315380148d0f4f40ae20fc19dfaebb986b6`).
Thus class `Road` cannot be used as an automatic 8×8 pavement deletion,
and the sizeable mixed band
demonstrates how coarse cells combine surface with useful surroundings.
The road-suppressed arm remains a *paired sensitivity* after a reviewed,
more precise road-part rule; roads remain valid in the primary exterior arm.

## Consequence

The nationally distributed challenge rejects promotion of the two simple
class-map rules. For the primary exterior generation, preserve exterior
cars, buildings, paths and road infrastructure; identify the camera's own
apparatus and enclosures using the actual cell context. Region-atom and
scene-atom evidence should nominate candidate cells, with the imported
segmenter as corroboration. The next audit must test any revised rule on
fresh source- and place-disjoint photographs, track both false exterior
removal and missed nuisance, and compare resulting axes under plausible
mask boundaries. No geography or caption term substitutes for a view of
the photograph.
