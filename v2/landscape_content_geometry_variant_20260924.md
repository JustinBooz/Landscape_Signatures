# Full eligible-image native geometry input

The all-row tunnel-filtered ViT-L vector file retains images whose visible
content is dominated by engineered tunnels or night capture. Geometry and
clustering cannot inherit the scene-eligible F3 interpretation while using
that all-row input. This variant materializes **every** image passing the
24 September content-eligibility rule, in original 7B row order, for full-data
native1024 geometry. It is a population restriction, not a random or
geographic sample. Its archive and original-row map keep every excluded image
addressable for sensitivity analysis and outside-scope scoring.

Inputs are the attested 293-atom-filtered ViT-L `iso` memmap, its matching
manifest and geodata, and the all-row eligibility index with strict
`tunnel_mass < 0.08 AND night_mass < 0.05` and finite scores. The builder
copies the vectors into `outputs_v2_vitl_content_geometry/embeddings_normed.mmap`,
selects and reindexes manifest/geodata consistently, preserves each original
row in `original_global_index` and `original_row.npy`, and writes an explicit
alignment back to the original ViT-L population. Vector parts have resumable
hash receipts. The completed generation pins source identities, full output
hashes and the input rule. A separate audit samples exact vectors and UIDs
and checks the full index map before geometry runs.

`LANDSCAPE_VARIANT=vitl_content_v2` resolves only this new output directory.
The registered full-data native geometry battery can use it once input audit
passes and the content-eligible F3 photograph review confirms that this
population is a defensible landscape starting point. Report excluded-source
and appearance sensitivity, never relabel 15.67M eligible rows as coverage
of all 16.58M photographs. The original all-image tunnel-filtered variant
remains a control.
