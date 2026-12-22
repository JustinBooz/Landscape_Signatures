# Isolated-signal recomputation: capture-removed ViT-L native vectors → geometry, regions, axes

Registered 2026-09-24 03:53 by the pipeline session under the user's ruling of 2026-09-24 03:50 ("recalculate the geometry, regions
and axes on the isolated landscape signal"; mixed atoms removed with the capture tier; ViT-L only; reduced battery on the controls;
everything else paused), before any computation on real data. It characterizes; it does not gate. No atom is removed from the
dictionary; a reconstruction arm is a *view* of the same frames.

## Question

How do the full-data geometry, the native region map and the explanatory axes of the ViT-L corpus change when the frame
representation is rebuilt from the region-atom dictionary without the atoms whose evidence is capture-consistent or mixed —
against two controls: the same rebuild with every atom (the dictionary's own reconstruction loss) and a rebuild from the
landscape-consistent atoms alone.

## Inputs (sha-256-pinned in the run receipt)

- The converged ViT-L region dictionary `lattice8_vitl_m32768_k64_s0_conv` (`params.pt`: `W_dec` 32,768 × 1,024, `b_dec` 1,024;
  BatchTopK, k = 64; the encoder read L2-normalized 8 × 8 region tokens, `s36_region_sae.py` Amendment 1).
- The pooled region responses `landscape_content_separation_20260923/pooled_region_responses/parts/<stem>.means.npz` (2,028 parts,
  all 16,576,564 frames; per frame the mean over valid regions of every atom's stored coefficient, zeros included; `contract.json`).
- The final per-atom synthesis `evidence_synthesis/atoms.parquet` (tiers; generation `final`, amendment 1).
- The 7B manifest (`outputs_v2_7b/manifest.parquet`, rows = global index) and the native ViT-L CLS memmap
  (`outputs_v2_vitl/embeddings_normed.mmap`, the geometry reference; its 80,294 zero-norm rows).

## Construction (per frame, exact by decoder linearity)

Let `m_f` be the frame's mean code vector (the pooled means; absent atoms are zero). For an atom set `S`:

`x_f(S) = b_dec + Σ_{a ∈ S} m_f[a] · W_dec[a]`

is the mean over the frame's valid regions of the dictionary's reconstruction of each region token restricted to `S`, because the
decoder is linear and the pooled mean is taken over the same valid regions. The vector lives in the unit-token space the
dictionary was fitted in. Each arm's frame vectors are L2-normalized and stored as a float16 memmap (N × 1,024) **by 7B row**, in
the s02 data contract every downstream step reads; frames with no observed response are zero rows (the manifest's `is_zero_vector`
convention) and must coincide with the CLS memmap's zero-norm rows.

Arms (variant ids, output dirs):

| arm | atom set S | variant | dir |
|---|---|---|---|
| **capture-removed** (primary) | all atoms minus the 1,742 capture-consistent and the 502 mixed (30,524 kept) | `vitl_iso_v2` | `outputs_v2_vitl_iso/` |
| full reconstruction (control) | all 32,768 atoms | `vitl_rec_v2` | `outputs_v2_vitl_rec/` |
| landscape-only (control) | the 6,042 landscape-consistent atoms | `vitl_lo_v2` | `outputs_v2_vitl_lo/` |

The `weak or uncertain` tier stays in the primary arm: the synthesis showed it is under-powered for the replication arms, not
non-landscape (RESULTS §3l).

## Identity attestation (before the alignment marker; F8 / F17)

Every pooled part carries `global_index`; the manifest's `global_index` column is its row number. The builder checks, for **all
16,576,564 rows**, that the part stem and local order reproduce the manifest's `(embedding_file, row_index_in_file)` and that
`image_uid` agrees with `capture_metadata/frames.parquet` where present; the zero-row set must equal the CLS memmap's zero-norm set;
2,000 random rows are re-derived from the code shards directly (the CSR codes, not the pooled means) and must match the memmap
to float16 precision. Only then is `V2_ALIGNMENT_ATTESTED.marker` written. Each part's output carries the sha of `atoms.parquet`,
`params.pt` and the part it came from; a part is skipped on resume only when those match.

## Reported reconstruction quantities (descriptive, per source and STL type)

`‖x(all) − x(S)‖² / ‖x(all)‖²` (the share of the reconstruction's energy removed by the arm), `cos(x(S), x(all))`,
`cos(x(all), CLS)` (how the mean-token reconstruction relates to the native CLS geometry; not a fidelity gate), the number of kept
atoms active per frame, and the zero-row count.

## Downstream: the existing instruments, unchanged, as new generations

1. **Geometry battery** (the ViT-L recipe `_run_vitl_geometry_battery.sh`, variant-parametrized): on the primary arm the full battery
   (edge ceilings; sharded GPU kNN k 50/100/200 with the k 5/10/25 prefixes; H0 persistence at k 50/5/10/25; HDBSCAN density; ID
   cross-check and extra estimators; geodesics; REFERENCE_ONLY k100 SNN graph + Leiden → clusterability; geometry concordance against
   the native ViT-L CLS through the identity row alignment). On the two controls the **reduced battery**: kNN, persistence, ID,
   REFERENCE_ONLY Leiden + clusterability, concordance against the native CLS. Primary on the 4090, controls on the 5090 (checkpointed,
   resumable, the display card's watchdog in mind).
2. **Native region discovery** (`vitl_region_discovery.py`, arm-parametrized; fields → regions → persistence → comparison) on the
   primary arm; agreement against the existing native ViT-L map (`content_regions_native_P_20260922`) by the existing comparison.
3. **Explanatory axes** (the registered DINO instrument, `dino_explanatory_axes_prereg.md`) on the primary arm; principal angles between
   its leading axes and the native ViT-L axes.

Comparison quantities, reported as differences with no threshold: native CLS → full reconstruction (dictionary loss) and full
reconstruction → capture-removed (the isolation effect) on intrinsic dimension, the H0 persistence profile, Leiden community count and
row-wise agreement (AMI), the clusterability report, geodesic concordance, region-lineage agreement and axis-subspace overlap; the
landscape-only control marks the far end of the same scale.

## Known-answer battery (synthetic; certified before real data)

(a) planted codes and a random decoder: the mean of per-region reconstructions equals the reconstruction of the mean code (≤ 1e-6);
(b) removing a planted atom set subtracts exactly that set's contribution; (c) frames with no observed response → zero rows, flagged;
(d) the attestation refuses a permuted identity and a wrong zero-row set; (e) a part built twice is byte-identical and skipped only
with a matching identity stamp; (f) float16 storage keeps cos(fp32, fp16) > 0.9999 on unit rows. The certificate carries the code sha
and this registration's sha-256; `build` and `attest` refuse without it.

## Outputs

Per arm: `embeddings_normed.mmap` (+ `embeddings_normed_shape.json`), `manifest.parquet` (byte copy of the 7B manifest), hard links of
the image-level sidecars, `V2_ALIGNMENT_ATTESTED.marker`, `reconstruction/{summary.json,certificate.json,complete.json}`; then the
battery, region and axis outputs in the variant dir. Memmap files live on DISK_2 (primary) and EXTERNAL_3 (controls) behind symlinks.
Numbers enter RESULTS §3m with the arm label.
