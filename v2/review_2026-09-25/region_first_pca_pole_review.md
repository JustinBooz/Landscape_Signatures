# Region-first ViT-L PCA: first photographic reading

25 September 2026, after the full 8×8 vector build and same-row PCA
control. This is a one-reviewer reading of 128 **held-out geographic
test-fold** originals: four source- and place-distinct examples at
each pole of the first 16 PCA directions. The full top-100 source mix
per pole is saved separately; balancing the four illustrated examples
must not be mistaken for balanced score extremes. Red cells show the
high capture-evidence 8×8 mask, blue the high tunnel-evidence mask.
The images and exact score/UID/tar provenance are under
`graph_pipeline/outputs_v2_vitl_regionfirst_geometry/pca_pole_photo_review_20260925/`.

These phrases describe what is visible in the small extreme panels.
They are **not accepted axis names** or population-level pole
characterizations. `candidate` means a coherent exterior contrast is
worth testing across more sources/places; `mixed` means a physical
contrast is entangled with capture/season/weather; `nuisance` means
obvious non-exterior or imaging effects occupy a pole.

| PCA direction | Negative pole in four photos | Positive pole in four photos | First reading |
|---|---|---|---|
| 1 | dim motorway scenes, vehicle bonnets, dusk | bright houses and gardens | mixed: source, lighting and built content |
| 2 | close forest canopy | urban streets and buildings | candidate exterior contrast |
| 3 | fenced green vegetation/field edges | snowy Alpine valley and buildings | mixed: terrain with season |
| 4 | open paved rural roads | snowy woodland and streams | mixed: surface/land use with season |
| 5 | snow, bright sky and glare | shaded wooded lanes | mixed: environment with exposure/season |
| 6 | very dark, blank or obscured views | open rural lanes | nuisance pole at negative end |
| 7 | fields, lanes, snow and open water | unrelated objects/structures and wooded road | uncertain coherence |
| 8 | dull residential roads and dashboard | railway, construction and infrastructure | mixed exterior/capture |
| 9 | cycling lanes and sunlit roads | cloud, fog and vegetated slopes | mixed weather/visibility |
| 10 | hedges and roadside vegetation | trains, rails and built infrastructure | candidate built-exterior contrast |
| 11 | close building façades | parks and open streets | candidate exterior spatial contrast |
| 12 | forest canopy | exposed rock, masonry and open underpasses | candidate exterior material contrast |
| 13 | wet gray views | vehicles, trains and an **indoor food photograph** | nuisance/scene-type mixture |
| 14 | dense waterside settlement | trails and exposed slopes with bikes/cars | mixed landscape/capture |
| 15 | trails, camera bags and a wayside structure | suburban streets and a night view | nuisance/visibility mixture |
| 16 | façades and shrubs | paths, cyclist and strong glare | mixed physical/light |

From the **uncapped top 100 held-out candidates** per pole, four of
32 poles come entirely from one source, six have at least 90 from one
source, and the median maximum source count is 62.5/100. The four
single-source poles are 1− (Mapillary expansion), 5− (Google),
6+ (Google), and 7+ (Google). This is concentration, not proof that
the backbone recognizes a camera source: geographic/scene coverage
also differs by source. No pole is certified by the four illustrated
examples. Need source-matched and place-blocked score tests, stronger
whole-scene nuisance handling, and comparison to F3 before naming.
