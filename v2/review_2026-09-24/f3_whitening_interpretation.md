# F3-L: attenuation is not nuisance removal

A controlled check of the current certified s32 MCCA implementation used two
independent, perfectly shared synthetic factors across three views. Scaling one
factor by 0.01 in only the anchor reduced its input variance by 10,000-fold while
retaining rank two. Both leading MAXVAR eigenvalues remained approximately 3 and
pairwise correlations approximately 1. Whitening can therefore undo the relative
amplitude attenuation of a retained direction.

This is a numerical/mathematical example, not evidence that the real regional-atom
filter is an invertible transform, or that its benefit vanishes. It explains why
pre-fit apparatus attenuation and post-fit cross-backbone agreement cannot jointly
certify clean landscape axes. The already armed caption probes and photographic
review must assess the new directions themselves. No running scientific inputs,
rank selection or fitting method are changed.

Receipt: `graph_pipeline/outputs_v2_vitl_iso/common_axis_panel_20260924/whitening_attenuation_fixture.json`.
Generator: NumPy default_rng(24), 3000×2 standard-normal float32 matrix, three
identical views, rank=2 and n_comp=2; rerun after multiplying anchor column 1 by
0.01. Calls use `s32_axis_discovery.mcca`; assert equal spectra within 1e-5 and
all within-component minimum pairwise correlations >0.99999.
