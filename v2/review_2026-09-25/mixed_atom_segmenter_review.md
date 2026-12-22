# Imported segmenter on the independent mixed-atom part challenge

25 September 2026. The locally cached, fixed Mapillary Vistas
Mask2Former scored the 47 exact, hash-receipted 224×224 photographs
from the prospective 48-case mixed-atom part challenge. The model's
65-class pixel map was pooled into the same 8×8 cells as the converged
ViT-L region-code response. For each case, the class fractions were
weighted by the target atom's positive regional response and checked
to sum to one. The complete class table, checkpointed class maps,
model snapshot hashes and software versions are under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge/segmenter_probe/`.
The [nine-case visual control](../../graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge/segmenter_probe/visual_controls.jpg)
shows original photograph beside the imported class map (blue Road,
red Ego Vehicle, green Vegetation, yellow Person; other classes grey).

The external model **corroborates some visually clear distinctions**.
For atom 1109 on the Google path/road photos, its response-weighted
Road fraction is **1.000** (global row 988989) and **0.993** (987001),
with zero Ego Vehicle or Car Mount. On the Mapillary expansion photo
14250462, where the dark bonnet is visible on closer inspection,
the model assigns **0.761 Ego Vehicle** and **0.230 Road** to atom 1109's
response. This is a meaningful independent correction to the first
visual reading of that photo.

It also shows **decisive transfer limits**. Apple bonnet photo
6957406 is **0.664 Car**, **0.270 Road** and **0 Ego Vehicle** on 1109's
response; Mapillary panoramic bonnet photo 3176486 is **0.832 Car**,
**0.123 Road** and **0 Ego Vehicle**. Treating all `Car` as apparatus
would then suppress ordinary external cars, which belong to the broad
visible exterior. On an indoor laptop/display photo (Commons 8721670),
the model assigns **1.000 Ego Vehicle** to 1109's response. Its
taxonomy cannot be used as a definitive interior or capture mask
outside its training domain. On Flickr 8858932, atom 1404's response
is partly classified Person (0.632), Mountain (0.244) and Bench
(0.123), confirming that this atom is not a pavement-only indicator
and showing another implausible imported class on a picnic scene.

The segmenter can be kept as a *separate corroborating view* for a
road-surface sensitivity and a capture-apparatus review queue. Its
class IDs must never directly determine exterior eligibility; those
decisions require actual part photographs, source transfer and
downstream stability. These 48 deliberately selected cases cannot
estimate its corpus error rate.
