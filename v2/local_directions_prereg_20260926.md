# Local directions within visual subsets and geographic regions (deliverable 5, design registered 2026-09-26 05:10; build after the atlas review)

**Question.** How much variation inside a visual subset or a geographic region is not described by
the global exact directions, and which additional directions describe it, without counting twice
what the global directions already explain?

**Subsets.** Visual: the communities of the exact graph at the scales of the sweep with at least
10,000 images, and the HDBSCAN leaf modes; geographic: 5-km blocks aggregated to biogeoregions and
cantons, and the regions the sweep reads out. Each subset is the set of its images' retained tokens.

**Accounting.** For a subset S with token covariance C_S (computed by the one-pass Gram
instrument restricted to S, or from stored per-block Grams where those exist): (1) the fraction of
tr(C_S) captured by the global top-R directions V (tr(Vᵀ C_S V)/tr(C_S)) for every R; (2) the
residual covariance after projecting out the global subspace, C_S^⊥ = (I − VVᵀ) C_S (I − VVᵀ), and
its exact spectrum; (3) the incremental fraction explained by the subset's own leading residual
directions, reported beside (1) at the same rank so that no variance is counted in both. Stability
by spatial split-half within the subset; source transfer as for the global directions.

**Reporting.** Per subset: the global-coverage curve, the residual spectrum, the incremental curve,
the leading residual directions characterized with the same atlas instrument (distribution over the
subset, geography, covariates, patch structure, atom composition, decile photographs).
No subset is named; no threshold decides which subsets "have" local structure.

Cost: one Gram pass per subset family (restricted accumulation), then algebra; photographs as for
the atlas. To be built after the 1,024-direction atlas is reviewed.
