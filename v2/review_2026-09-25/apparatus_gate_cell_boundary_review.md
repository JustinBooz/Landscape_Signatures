# Eight-by-eight cell check of the prospective apparatus gate

25 September 2026. After the photo-level transfer verdict was frozen, the
exact 224-pixel archived review images from the independent 96-photo panel
were enlarged to a numbered 8×8 grid. Red outlines show the unchanged
bottom-connected component's cells at ≥50% model coverage; cyan outlines
show 20–50% coverage. The numbered cards are under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/apparatus_atom_gate_transfer_independent/candidate/grid_inspection/`.
`scripts/one_off/render_apparatus_gate_cell_grids.py` reproduces all 16
cards and a hash receipt from the exact photos and saved model maps; its
synthetic rendering battery passed.
This is a direct boundary audit of **all 16 component-nominated photos**,
including the rejected parked exterior car and one with only uncertain
cells. It was done after the joint gate was scored, so it is diagnostic,
not a prospective accuracy estimate.

The component-only rule has 145 ≥50%-coverage cells and 36 uncertain cells
across the panel. The atom-1109 photo-level gate removes the parked-car
case's 12 marked cells, leaving **133 would-be suppressed cells across 14
photos**. Two photos have a component but only one or two marked cells
with positive atom response: Mapillary pano rows 3095211 and 3179860.
In the numbered originals, their 20 and 11 marked cells respectively do
appear predominantly to cover the camera vehicle's visible hood. This is
evidence that the photo-level gate can extend a localized atom cue over a
coherent component. It is **not** evidence that each of the 133 cells is
pure capture apparatus.

The boundary review identifies counterexamples to that stronger claim.
In expansion row **15245109**, marked cell **62** contains visible green
roadside/road environment at the edge of a rain-obscured dashboard area.
In expansion row **13712409**, marked cell **48** straddles exterior road
and the camera-vehicle edge. In sequence row **9683907**, marked cells
around **54–55** straddle the roadside/retaining wall and vehicle
foreground; a hard 8×8 deletion would remove useful exterior along with
the apparatus. Stored model-component coverage is 52.4% in cell 48,
57.8% in cell 62, and **99.6%/82.5% in cells 54/55**. Raising the cell
coverage threshold alone will not cure the latter model error. A threshold
of 80% would leave 100 of the 133 joint-gate cells across 12 photos on
this same panel; it is only a retrospective sensitivity, not a validated
new mask. Stored atom-1109 response is also **positive** in those
boundary/exterior cells (0.301, 0.475, and 0.398/0.283 respectively).
Conversely, 19 of 20 apparently bonnet-dominant cells in pano row
3095211 have zero atom-1109 response. A per-cell positive-atom rule would
both retain most of that hood and still delete some exterior. The entire
12-cell parked-car component in pano row
**3198522** is visibly exterior and is correctly rejected by the joint
gate. In sequence row **9590519**, the component produces four uncertain
cells but no ≥50% cell; the photograph is enclosed tunnel and still needs
an independent interior decision. Two other nominated photos
(**13625617**, **16116723**) show a dashboard inside a tunnel: removing
the dashboard would leave an enclosed tunnel, not an exterior scene.

Thus the 14/14 apparent photo-level apparatus precision cannot be
promoted to cell-level suppression precision or whole-image exterior
eligibility. The 50% bitmap clips valid exterior at boundaries, and the
apparatus cue does not solve enclosure. The next candidate must keep
boundary cells uncertain or require much higher component coverage,
then test that rule on independently selected exact photos with
cell-level exterior-preservation and apparatus-removal counts. The
primary exterior mask remains unpromoted.
