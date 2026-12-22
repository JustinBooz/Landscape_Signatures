<!-- Sparse archive, mask, dictionary, manifest and identity data contracts (read-only exploration).
     Output of a sub-agent of the 2026-10-02 planning session, saved verbatim. Not an accepted result and not a contract:
     where it differs from v2/multilevel_axis_implementation_20261002.md or from Codex's plan review, those govern. -->

I've finished the read-only survey. Nothing heavy was run: only JSON reads, parquet footers and first rows, `.npy` headers, and a few tiny slices.

## Headline facts

- **The archive is complete and contiguous.** 16,576,564 rows, 1,060,900,096 tokens, 68,573,431,153 nonzeros, 2,028 shards with no gaps. It sits on an `ntfs3` mount.
- **Values file:** fp16 bits stored as `uint16`. Read with `.view(np.float16)`, never a numeric cast.
- **Index/value files are padded:** 128 GiB each on disk, logical length `nnz`. Always open them with `shape=(nnz,)`.
- **Within a token, entries are in descending activation order. Atom indices are not sorted.** I confirmed this on tokens 0–2.
- **`token_l2.npy` is the L2 norm of the fp16 code values.** It is not the raw ViT-L token norm. That one is in the per-shard `.norms.npy`.
- **Mask bit layout:** bit `c` of the little-endian `uint64` is cell `c`, and 1 means retained. Popcount equals `retained_regions` on the rows I checked.
- **Every retained cell has a nonzero code.** The Gram count of retained nonzero tokens (848,227,049) equals the mask's E-cell count exactly.
- **Patch-missing rows:** 80,294 rows have no patch data. They are exactly the 5,138,816 invalid mask cells (80,294 × 64) and the 80,294 zero-norm CLS rows.
- **No per-row recorded-capture/sequence/duplicate identity exists for all 16.58M rows.** The adopted "corrected capture key" (s44) is a source|day|camera drive proxy, not a panorama-parent key. Google rows get no day, so each Google view becomes its own singleton key.
- **An identity-aligned full ViT-L CLS store does exist.** No file is defined as the "reviewed wholly admissible population".

Abbreviations below: `OO` = `/home/jubooz/landscape_signatures/scripts/one_off`, `GP` = `/home/jubooz/landscape_signatures/graph_pipeline`, `ARCH` = `/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925`.

---

## A. Readers

### A1. `OO/direct_atom_flat_codes.py` (171 lines): builder only, no public reader function
- **Constants:** `OUT=ARCH` (L18), `SPEC=T.SPEC` (L19), `NTFS_GROW=32 GiB` (L20).
- **`flush_slice(array,start,stop)`** (L22–28): flushes only the 4 KiB-aligned byte range of a slice through `array._mmap.flush`. This avoids syncing the whole 128 GiB NTFS mapping.
- **`ensure_large_file(path,bytes_needed)`** (L30–39): grows the file with `os.ftruncate` in 32 GiB steps. Comment: "NTFS3 rejects one huge extension".
- **`token_norms(ptr,values)`** (L41–50): numba function returning per-token L2 as float32.
- **`run()`** (L73–167) builds the layout from `B.INDEX/inventory.json` (2,028 shards, in inventory order), then:
  - `ptr[tl:th]=p[:-1].astype(np.int64)+lo` (L144). The pointer is global and absolute.
  - `ix[lo:hi]=a.astype(np.uint16)` (L145).
  - `val[lo:hi]=v.astype(np.float16).view(np.uint16)` (L146).
  - `norm[tl:th]=token_norms(...)` (L147).
  - Final pointer `ptr[tokens]=nnz` (L159).
- **How files are opened** (L125–128):
  - `indptr.npy`: `np.load`, int64, `(tokens+1,)`.
  - index/value `.mmap` files: `np.memmap(uint16, shape=(nnz,))`.
  - `token_l2.npy`: `np.load`, float32, `(tokens,)`.
- It never opens `.global_index.npy`. Row ranges come purely from inventory order (L91–102).
- No masks, GPU, torch or cupy.

### A2. `OO/sparse_atom_full_gram.py` (470 lines)
- **Constants** (L34–44):
  - `OUT=GP/outputs_v2_vitl_sparse_atom_gram_20260925`; `STORE=/media/jubooz/DISK_3/v2_sparse_atom_gram_20260925`.
  - `D=B.M=32768`, `FOLDS=4`.
  - `GPU_FOLDS={0:(0,2),1:(1,3)}`, `GPU_NAME={0:'5090',1:'4090'}`.
  - `PAIR_BUDGET=40_000_000`, `PILOT_PARTS=10`.
- **`source(stem)`** (L46) and **`cohorts(layout)`** (L48–57): source cohorts derived from the stem; asserts they are contiguous.
- **`select_fold(ptr,idx,val,norms,bits,fold,want)`** (L59–84, numba): keeps tokens whose row is in fold `want`, whose mask bit is 1, and whose `norms[t]>0`. Returns `(optr int64, oidx int32, oval float64 = val/norm)`.
- **`duplicate_atoms`** (L86–96), **`batches(optr,budget)`** (L98–105).
- **`accumulate(acc,sums,count,optr,oidx,oval,dim,method,budget)`** (L107–134): the GPU path. Uses torch on CUDA in float64 with `index_add_` or `index_put_(accumulate=True)` and builds the upper form `G=R+Rᵀ−diag(R)`. **No cupy.**
- **`read_part(part,ptr,ix,val,norms,bits,fold)`** (L143–151), the verified slice reader:
  ```python
  p=np.asarray(ptr[tl:th+1],np.int64)-lo            # local pointer
  a=np.asarray(ix[lo:hi],np.uint16)
  v=np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)
  n=np.asarray(norms[tl:th],np.float32)
  b=np.asarray(bits[part['row_start']:part['row_end']],np.uint64)
  ```
- **`open_archive()`** (L153–161): returns layout, ptr, ix, val (memmaps with `shape=(nnz,)`), norms, `primary_bits`, and `row_fold.npy`.
- **`gpu_device(card)`** (L163–170): asserts `CUDA_DEVICE_ORDER=PCI_BUS_ID`, a single visible device, and that the card name matches.
- **Pipeline stages:** `prepare` (L212–240) builds 5-km block-hash folds from `GP/outputs_v2_7b/landscape_signal_index_20260923/metadata/*.parquet`. Then `run_parts`, `pilot`, `worker` and `finalize` (L242–460).

### A3. `OO/sparse_atom_token_scores.py` (221 lines), CPU only (scipy)
- **Constants** (L36–42):
  - `R_AXES=env TOKEN_SCORES_R (256)`, `WORKERS=env (8)`, `POOL=64`.
  - `N_COMPACT=15902406`, `GEO=GP/outputs_v2_vitl_maskaware_regionmean_geometry`.
- **Functions:** `update` (pole rule, L48–62), `image_descriptors` (per-image mean/var/cov/argmax, L64–89), `prepare` (L107–130), `worker` (L132–182), `finalize` (L184–212).
- **Verified reading block** (`worker` L151–160):
  ```python
  p=np.asarray(ptr[tl:th+1],np.int64)-lo
  ai=np.asarray(ix[lo:hi],np.int32);v=np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)
  X=sparse.csr_matrix((v,ai,p),shape=(th-tl,B.M))
  keep=R.unpack(bits[part['row_start']:part['row_end']]).reshape(-1)
  ...good=nr>0 ... X.data/=np.repeat(nr,np.diff(X.indptr))
  ```
- **Compact crosswalk:** compact rows come from `searchsorted(original,…)` (L143, L164). Eligibility is `retained>=8` (L162).

### A4. Helpers the readers import
- **`OO/build_exterior_mask_v1.py`:** `pack` (L31–33), `decide` (L36–45), `sha`, `save`.
- **`OO/reconstruct_exterior_mask_v1.py`:** `unpack` (L23–25).
- **`OO/build_region_first_exterior_sensitivity.py`:**
  - `N, D, M = 16576564, 1024, 32768` (L25).
  - `CODES` (L20), `PARAMS` (L22), `INDEX` (L17).
  - `csr` (L49–54), `sha_bytes` (L36–40).

### A5. Obsolete vs. verified
No function carries an in-code obsolete or legacy marker. The designation comes from `/home/jubooz/landscape_signatures/v2/multilevel_axis_build_handoff_20261001.md` L46 and L52.

**Obsolete selectors, limits and eligibility:**
- token_scores:
  - Axis limit `R_AXES` (L36).
  - Minimum-eight eligibility (L162).
  - `N_COMPACT` and the `original_row` crosswalk (L42, L115, L136, L143, L164).
  - `POOL`/`update` pole selection.
  - `image_descriptors` pooled means.
- gram:
  - `select_fold` with `row_fold.npy` (old 5-km folds).
  - `cohorts`, `GPU_FOLDS`/`GPU_NAME`.
  - Token-frequency weighting implicit throughout.
- `reconstruct_exterior_mask_v1.decode`/`pool_codes`: pooled mean plus `count>=8` (L28–55).
- `build_region_first_exterior_sensitivity.unpack(capture_bits,tunnel_bits)` and `compute` (`kept>=48`): the pre-mask-v1 selector.
- `direct_atom_token_sketch.py`: random-projection sketch with `n>=8`.

**Verified readers and idioms:** `G.open_archive`, `G.read_part`, the token_scores L151–160 block, `R.unpack`, `M.pack`, and `layout.json`.

### A6. Other `sparse_atom_*` / `direct_atom_*` scripts in `OO/` (first docstring line)

| Script | Purpose |
|---|---|
| `direct_atom_candidate_family_audit.py` | Fixed-panel recall audit of candidate families vs. union oracle |
| `direct_atom_candidate_recall_audit.py` | Source/coverage audit of pooled-100 recall |
| `direct_atom_exact_gpu_rerank.py` | Exact sparse token-field rerank on GPUs |
| `direct_atom_exact_kernel.py` | Exact smooth-position kernel on masked sparse 8×8 atoms |
| `direct_atom_exact_parallel.py` | Parallel exact sparse region-token rerank |
| `direct_atom_exact_rerank.py` | Final Gaussian-position rerank |
| `direct_atom_mask_overlap.py` | Observed-footprint Gaussian overlap |
| `direct_atom_self_energy.py` | Exact self-kernel normalization per image (writes `ARCH/self_energy.npy`) |
| `direct_atom_selfmask_support.py` | Paired full/partial support diagnostic |
| `direct_atom_sketch_ivf.py` | GPU IVF retrieval pilot |
| `direct_atom_sketch_ivf_token_audit.py` | IVF shortlist recall audit |
| `direct_atom_sketch_knn.py` | Exhaustive CountSketch kNN on GPUs |
| `direct_atom_spatial_countsketch.py` | Full-corpus atom-derived candidate sketch |
| `direct_atom_spatial_countsketch_w.py` | Width-parameterized CountSketch |
| `direct_atom_spatial_sketch_audit.py` | Fixed-query sketch recall audit |
| `direct_atom_token_rerank.py` | Smooth token-field kernel rerank |
| `direct_atom_token_sketch.py` | Smooth 8×8 token-kernel feature map |
| `direct_atom_token_sketch_range.py` | Disjoint-shard worker for the token field |
| `sparse_atom_axis_poles.py` | Source-balanced pole photo candidates |
| `sparse_atom_axis_source_transfer.py` | Source transfer of fitted axes |
| `sparse_atom_direction_atlas.py` | Whole-corpus characterization of every exact direction |
| `sparse_atom_direction_photos.py` | Decile photographs for the atlas |
| `sparse_atom_exact_spectrum.py` | Exact spectrum from stored Grams |
| `sparse_atom_expand_rung.py` | Expand a converged search basis |
| `sparse_atom_full_moments.py` | Exact first/second atom moments |
| `sparse_atom_full_spectrum.py` | Checkpointed covariance passes (`shard_product` used by the gram pilot) |
| `render_sparse_atom_axis_poles.py` | Pole contact sheets |

About 40 `_run_*` / `_execute_*` shell wrappers also exist. No other filenames contain `atom_token`.

---

## B. Archive `ARCH`

**Filesystem** (`findmnt`): `/media/jubooz/DISK_1`, `/dev/nvme1n1p1`, **ntfs3**, options `rw,nosuid,nodev,relatime,uid=652631,gid=1029,acl,iocharset=utf8,prealloc`.

**Directory listing (bytes):**

| File | Size |
|---|---|
| `indices_uint16.mmap` | 137,438,953,472 (128 GiB; logical 137,146,862,306; padding 292,091,166) |
| `values_uint16.mmap` | 137,438,953,472 (same padding) |
| `indptr.npy` | 8,487,200,904 |
| `token_l2.npy` | 4,243,600,512 |
| `layout.json` | 680,667 |
| `self_energy.npy` | 66,306,384 |
| `complete.json` | 877 |
| `battery.json` | 358 |
| `progress.json` | 47 (stale: `shards 2025`) |
| `self_complete.json` / `self_contract.json` / `self_progress.json` | 298 / 386 / 44 |
| `exact_kernel_battery.json` / `exact_parallel_battery.json` / `exact_parallel_contract.json` | 360 / 373 / 991 |

Subdirectories:
- `parts/`: 2,028 receipts with `nnz_start/end`, `token_start/end`, `source_sha256` (of the shard's `codes.npz`), and `output_sha256` (`sha_bytes(ptr,ix,val,norm)` slice).
- `self_parts/`: 166 receipts.
- `exact_parallel_parts/`: empty.

**Headers:**
- `indptr.npy`: `(1060900097,) int64`, header 128. `indptr[0]=0`, `indptr[-1]=68,573,431,153`.
- `token_l2.npy`: `(1060900096,) float32`.
- `self_energy.npy`: `(16576564,) float32`.

**`layout.json` top-level keys and values:**
- `rows=16576564`, `tokens=1060900096`, `nnz=68573431153`.
- `index_dtype='uint16'`, `value_dtype='float16_bits_uint16'`, `pointer_dtype='int64'`.
- `inventory_sha256=d664e3de…`, `script_sha256=e2a5b42a…`, `initial_script_sha256=578d5c79…`, `spec_sha256=6202b99e…`.
- `transport_patch='NTFS bounded growth and range flush; receipts reverified'`.
- `parts[2028]`, each with keys `stem, row_start, row_end, token_start, token_end, nnz_start, nnz_end, source_bytes, source_mtime_ns`.

**Layout checks I ran:**
- Parts are contiguous and `token_* = 64·row_*`.
- Rows per part range 8–20,000. Nonzeros per part range 17,280–105,015,878. Mean is about 64.64 nonzeros per token.

**Shard boundaries by source cohort** (half-open):

| Cohort | Parts | Rows | Stem prefix |
|---|---|---|---|
| corrected-google | 0–163 | 0–3,083,084 | fov90 |
| corrected-mapillary_pano | 164–173 | –3,233,738 | fov90 |
| corrected-mapillary_pano_ch | 174–352 | –6,774,402 | fov90 |
| corrected-apple | 353–452 | –8,714,186 | fov_capped |
| corrected-commonscore | 453–483 | –8,773,290 | native |
| corrected-flickrcore | 484–604 | –9,014,115 | native |
| corrected-mapillary_sequence | 605–696 | –9,929,897 | native |
| expansion-mapillary_expansion | 697–2027 | –16,576,564 | native_corrected |

**`complete.json`:**
- `complete:true`, rows/tokens/nnz as above.
- `layout_sha256=8f3aff3d0439…` (matches the sha of `layout.json`).
- Product hashes: `indptr 4f86b3d4…`, `indices 66f9fc3e…`, `values aab8d947…`, `token_l2 3bd44fd8…`.
- `scope`: "Exact original-row 8x8 sparse atom codes, lossless index and fp16 bit transport".
- Downstream contracts cite `flat_sha256 = sha(complete.json) = 763bdf065d74…`.

---

## C. Mask: `GP/outputs_v2_vitl_exterior_mask_v1_20260925/`

**Files:**
- Six bit arrays at 132,612,640 bytes each: `primary_bits.npy`, `relaxed_bits.npy`, `strict_bits.npy`, `confound_bits.npy`, `uncertain_bits.npy`, `invalid_bits.npy`.
- `retained_regions.npy` and `eligible.npy`: 16,576,692 bytes each.
- `battery.json`, `contract.json`, `complete.json`, `caption_inventory.json`.
- `parts/`: 2,028 receipts.
- `validation/`: includes `mask_validation.json` and `selected.parquet`.
- `comparability/`.
- No `.marker` files.

**Headers:** every `*_bits.npy` is `(16576564,) uint64` (`<u8`). `retained_regions` is `uint8`; `eligible` is `bool`.

**`contract.json`** (identical to `battery.json["contract"]`):
- Rows 16,576,564; 2,028 shards; `min_E_cells 8`.
- Rules: primary `[2/3, 0.10]`, relaxed `[0.60, 0.15]`, strict `[0.75, 0.075]`.
- Source: canonical float16 part-evidence ledger. Input hashes include inventory `d664e3de…`.

**`complete.json`:**

| Field | Value |
|---|---|
| eligible | 15,902,406 |
| intact | 3,280,284 |
| E_cells | 848,227,049 |
| C_cells | 66,046,101 |
| U_cells | 141,488,130 |
| invalid_cells | 5,138,816 |
| contract_sha256 | `58b44ab0…` |
| primary_bits product hash | `11b29c7d5e74…` |

Scope: "Candidate frozen dominance mask; semantic validation separate".

**Semantics:** E means L ≥ 2/3 and N ≤ 0.10 (`v2/exterior_mask_v1_20260925.md` L9–10). Here L is the landscape mass share and N the capture-plus-tunnel share. `primary_bits = pack(E)`, so **1 means retained**.

**Bit order code:**
```python
# build_exterior_mask_v1.py L31-33
return np.packbits(a,axis=1,bitorder='little').copy().view('<u8').ravel()
# battery L63-64: cells 0 and 63 -> int(bits[0])==2**63+1
# reconstruct_exterior_mask_v1.py L23-25
np.unpackbits(np.asarray(bits,dtype='<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').astype(bool)
# sparse_atom_full_gram.py L70
if ((bits[row]>>np.uint64(t%64))&np.uint64(1))==0: continue
# OO/atom_retained_qualification_20261001.py L22, L32
int(bits[g]).bit_count();  (int(bits[z.global_row])>>c)&1
```

**Observed rows:** `0xbfd1ffffffffffff` and similar. Cells 0–47 are set; the cleared bits are among cells 48–63.

**Cell convention:** `cell = 8*row + column` (token_scores L75/L200; handoff L50).

---

## D. Dictionary: `GP/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/`

**Location:** this path is a symlink to `/media/jubooz/DISK_1/v2_region_sae_conv/lattice8_vitl_m32768_k64_s0_conv` (ntfs3).

**Files:**

| File | Contents |
|---|---|
| `atoms.npy` | 67,108,992 bytes; `(32768,1024) float16` (W_dec in fp16, max diff 5e-5) |
| `atoms.parquet` | 4,920,339 bytes |
| `block_ids.npy` | `(2161,) int64` |
| `ckpt.pt` | 805,717,235 bytes |
| `fit_codes.npz` | 4,362,497,359 bytes |
| `params.pt` | 268,572,883 bytes |
| `CONVERGED` / `COOLED` | 110 / 149 |
| JSONs | `summary*.json`, `score_meta.json`, `consensus_atoms.json`, `link_report.json`, `panel_summary.json`, `seed_reproducibility_reports.{json,md}` |
| `codes.interix_ntfs3g_2026-09-17` | Interix "IntxLNK" stub file |

**`codes`** is a symlink to `/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv` (**exfat**). It holds 2,028 each of `.codes.npz`, `.global_index.npy` and `.norms.npy`, plus `score_progress.json` and `panel_acc.npz`.

**`params.pt`:**
- `W_enc (1024,32768)`, `b_enc (32768,)`, `W_dec (32768,1024)`, `b_dec (1024,)`, all float32.
- `_meta={d_in 1024, dict_size 32768, k 64, seed 0, selector 'batchtopk', thresh_ema 0.024132423002668196}`.
- W_dec rows are unit-norm: 0.99999982–1.0000001 on the first 2,000 rows. The design note at `GP/interrogation/sae.py` L5–6 says the same.

**Encoding:**
- Input is the L2-normalized token (`GP/s36_region_sae.py` L66–68, L561–563).
- `relu((x−b_dec)@W_enc+b_enc) > thresh_ema`, capped at 4k = 256 entries via `topk`, so L0 varies per token (`sae.py` L313–337).
- Stored per shard as int16 indices, fp16 data, int64 indptr (`s36` L182–188).

**`summary.json`:**
- k 64, Matryoshka, 149 epochs.
- `eval_fvu_spatial_holdout 0.1189`, `dead_frac_eval 0.2326`.
- Split `spatial_block_5km_frac0.05`, `n_rows 12,800,000`.
- `module_sha1 f32265d9…`.

**Hashes:** there is no sha256 inside this directory. The `params.pt` sha256 is recorded as `decoder_sha256 cbefebb697eb…` in `GP/outputs_v2_vitl_exterior_v1_primary/contract.json`.

**Seed siblings exist:** `…_s1_conv` and `…_s2_conv` are symlinks to `/media/jubooz/DISK_1/v2_region_sae_conv/…`. Each has atoms, ckpt, `fit_codes`, params and summaries. **They have no corpus `codes` and no `score_meta`.** Seed agreement: median per-atom best-match cosine 0.142; 1,693 atoms are stable at cos ≥ 0.8.

---

## E. Identity and metadata

### E1. Manifest
**Path:** `GP/outputs_v2_vitl/manifest.parquet` (1,898,761,280 bytes).
- Its footer is identical to `GP/outputs_v2_7b/manifest.parquet`. The attestation marker calls it a byte copy (`manifest_sha1 457684e0…`).
- 16,576,564 rows in 16 row groups of 1,048,576. Row-group statistics show `global_index` equals row position.

**Schema (35 columns):**
- `image_id` str, `global_index` i64, `embedding_file` str, `file_index` i64, `row_index_in_file` i64
- `norm_easting` f64, `norm_northing` f64, `lv95_easting` f64, `lv95_northing` f64
- `source_dataset` str, `embedding_norm` f64, `is_zero_vector` bool, `is_low_norm` bool
- `sample_key` str, `image_type` str, `image_uid` str, `source` str, `pano_id` str, `suffix` str
- `is_ugc` bool, `capture_date` str, `lat` f64, `lon` f64, `license` str
- `crop_version` i8, `fov` f64, `fov_variant` str, `resolve` str
- `camera_type`, `camera_make`, `camera_model`, `mapillary_image_id`: str
- `dup_group_size` i64, `is_duplicate_coord` bool, `spatial_split` str

**Examples:**
- `gi=0` and `gi=1`: Google, `pano_id '---JQYJruWK_ciAXyJoZ-g'`, suffix `0_180` / `90_270`, `img1`, `capture_date '2024-10'`, LV95 (2687390.999, 1087704.178).
- `gi=2`: same pattern with suffix `0_180` and date `2023-05`.

**First row of each other cohort:**
- **mapillary_pano / pano_ch:** epoch-ms date strings.
- **apple:** suffix `face0_face2`, ISO date with timezone.
- **commons / flickr:** `image_type 'img'`, suffix `''`, dates as `YYYY-MM-DD HH:MM:SS`.
- **mapillary_sequence:**
  - `pano_id` is a pair `'<id>_<id>'` and suffix is `seq`.
  - `mapillary_image_id` is set; `dup_group_size` is 1 or 2.
  - Camera make/model are present.
- **expansion:**
  - `pano_id = mapillary_image_id`, suffix `expansion`, `image_type 'img'`.
  - ISO date with timezone.

### E2. Which columns answer which identity question
Column meanings are documented in `/home/jubooz/landscape_signatures/scripts/archive_ingestion/build_corrected_manifest.py` L31–40 and L380–441.

| Need | Column(s) |
|---|---|
| Original global row | `global_index` |
| Source/provider | `source` (8 values), `source_dataset`, `is_ugc`, `license` |
| Panorama parent | `pano_id`. The atlas key adds the source family (E3). |
| Canonical view | `sample_key` + `image_type` (img1/img2 for pair samples, img for single frames) and `suffix`; `image_uid` is "THE v2 join key" |
| View geometry/crop | `fov`, `fov_variant`, `crop_version` (0 native, 2 crop, 3 lens-corrected), `resolve` |
| Capture sequence/drive | **No column.** Mapillary rows can join `mapillary_image_id` or the `sample_key` id to the census `sequence_id`. |
| Timestamp | `capture_date`, mixed formats |
| EPSG:2056 | `lv95_easting`, `lv95_northing` (also `lat`/`lon`) |
| Duplicates | `mapillary_image_id` + `dup_group_size` (sequence cross-pano exact duplicate); `is_duplicate_coord` (builder L833 calls it "near-useless") |
| Caption crops | Not manifest rows |

### E3. Capture-key, parent and sequence code
- **Adopted corrected capture key:** `GP/s44_content_regions.py`.
  - `_parse_day` (L560–574) contains the F19 fix (`format="mixed"`).
  - `_sequence_key` (L577–589): `source|day|camera_make|camera_model`. Rows with no day (Google month-only, NaT) become `row|<row>` singletons.
  - Called from `cmd_fields` (L653). `code_sha` is sha1[:12] = **549b504c4e02**, which matches the current file.
  - Documents: `v2/RESULTS.md` L3635, L3644–3647, L3662, L3882–3885; `v2/README.md` L134.
- **Other keys in the repo:**
  - `GP/s40_targeted_caption_select.py:capture_key` (L65): capture day × camera.
  - `GP/stl_visual_features.py:capture_keys` (L13): reuses `_parse_day`.
  - `GP/attention_lane/downstream/contract.py:capture_key` (L196): the source × raw capture_date × camera badge.
  - `GP/s26_local_spectrum.py:capture_codes_from_frame` (L626): first present of `sequence_id…pano_id`, refined by a 10 m cell (L283–286).
  - `GP/attention_lane/place_model/train.py:sequence_ids` (L173–184): Mapillary census `sequence_id`, otherwise a badge. `capture_safe_groups` (L201–211) does union-find.
  - `…/place_model/eval2/splits.py`: `pano_ids` (L29–34) and a 15 m same-sequence buffer with pixel-sha deduplication (L37–70).
  - `OO/field_location_atlas_20261001.py:parent_keys` (L48–50): `source` (pano/pano_ch merged to `mapillary`) + `':' + pano_id`.
  - `GP/v2_dedup/selector.py`: exact duplicates on `mapillary_image_id`/pHash, then one row per pano per 10 m cell.
- **Spec:** `v2/multilevel_axis_model_design_20261001.md` §3 (L38–56) and the split rules (L167–174).

### E4. Existing per-row identity stores (none is complete, verified parent + sequence + duplicate)
- **`GP/outputs_v2_vitl/attention_lane/eligibility_20260927/rows.npz`:** all 16,576,564 rows.
  - `capture int32`: the source|raw-date|camera badge, 6,917,946 groups (`rows_complete.json`).
  - Also `place`, `compact`, `source`, E/U/C/I counts.
  - Written by `OO/attention_eligibility_audit.py` L39–48.
- **`…/field_location_neighborhood_atlas_20261001/parents.parquet`:** 1,835,510 rows (`source, pano_id, lv95_*, parent_key, scored_view_count`). Built from `…/field_location_atlas_20261001/panoramic_view_frame.parquet` (7,302,900 rows: `global_index` [compact], `original_global_index`, `source`, `pano_id`, …). Panoramic sources only, Swiss-covered, compact rows only.
- **`GP/outputs_v2_7b/content_regions_fixedkey/FD/frame_draw.parquet`:** 2,184,877 drawn rows (`row, cell, block5, seq`), code_sha 549b504c4e02; 573,491 keys, 1,629,743 dated rows.
- **`GP/outputs/mapillary_offroad_census/census_enriched.parquet`:** 18,544,276 Mapillary ids with `sequence_id, creator_id, captured_at, is_pano…`. Needs a join.
- **Smaller stores:**
  - `/home/jubooz/landscape_signatures/v2_data/expansion_crops/mapillary_expansion/expansion_identity.parquet`: 6,646,667 rows, no sequence id.
  - `GP/outputs_v2_7b/dedup/population_*.npy`: dev-only row sets.

### E5. `GP/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy`
- It is a symlink to `GP/outputs_v2_vitl_exterior_v1_geometry/original_row.npy`. Header `(15902406,) int32`, values `[0..4] … 16576518`, sha256 `c27fbb7c…`.
- **Written by** `OO/prepare_exterior_v1_geometry_variant.py` L159–177: `rows=np.flatnonzero(eligibility).astype(np.int32)`, using `outputs_v2_vitl_exterior_v1_primary/eligible.npy` (which is `count>=8`).
- **Symlinked by** `OO/prepare_atom_field_fast_geometry_variant.py` L59–61, which also asserts it equals `flatnonzero(retained>=8)` (L30).

---

## F. Source `.global_index.npy` files and identity receipts

**Location:** `/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv/{stem}.global_index.npy` (exfat, int64). They are reached through `B.CODES`. They were written by `s36 cmd_score` (L566) from the manifest's `global_index`.

**Readers include:**
- `build_exterior_mask_v1.py` L92–93: asserts the index equals `arange(cursor, cursor+n)`.
- `build_exterior_part_evidence_ledger.py` L81–90 and L140–145.
- `reconstruct_exterior_mask_v1.py` L38–39 and L109–113.
- `index_landscape_signal.py` L249–250, with `check_rows` (L76–80) verifying bijection against the manifest shard/local row.
- `atom_retained_qualification_20261001.py` L26–27.

**Receipts that verified identities:**
- `GP/outputs_v2_7b/landscape_signal_index_20260923/`:
  - `inventory.json` records a per-shard sha256 of every `.global_index.npy`.
  - `certificate.json`: 22 tests PASS, including "noncontiguous global rows", "shard identity refusal" and "local row refusal".
  - Also `prepare.done.json` (`patch_missing 80,294`), `complete.json`, `native_shard.npy` and `native_local.npy`.
- `GP/outputs_v2_vitl_exterior_part_evidence_20260925/parts/{stem}.json` (`key.index_sha256`, `row0`, `rows`) and `complete.json`.
- `GP/outputs_v2_vitl_exterior_mask_v1_20260925/parts/{stem}.json` (`key.start/rows/index_sha256`).
- `GP/outputs_v2_vitl_exterior_v1_primary/parts/{stem}.json` (`index_sha256`, `code_sha256`) and `contract.json`.
- `…/multilevel_design/retained_qualification/{frames.parquet,summary.json}`: the 2026-10-01 per-frame check `ids[row]==global_row`.
- The archive's own `ARCH/parts/*.json` hash `codes.npz` only, not `global_index`.
- Example cross-check: shard `fov90__corrected-google-000000` has index sha `9bbe7e61…` in the inventory, the mask parts, the ledger and the primary receipts, and `start 0`.

---

## G. `GP/outputs_v2_vitl/region_axes/gather/`

**Files (bytes):**

| File | Size | Header |
|---|---|---|
| `fit8_aligned.npy` | 26,214,400,128 | `(12800000,1024) float16` |
| `fit8_aligned.cell_means.npy` | 262,272 | `(64,1024) f32` |
| `fit8_7b_p256.npy` | 6,553,600,128 | `(12.8M,256)` |
| `fit8_7b_p256.npy.meta.npz` | 8,424,152 | `mu(4096)`, `V(4096,256)`, `ev(256)` |
| `fit4_vitl.npy` | 6,553,600,128 | `(3.2M,1024)` |
| `fit4_{7b,aim,vjepa2}.npy` | 1,638,400,128 each | — |
| `fit4_*.cell_means.npy` | small | — |
| `cls_scores_partial.npy` | 24,000,128 | `(200000,30) f32` |
| `frames.parquet` | 45,312,173 | see below |
| `gather_meta.json` | 306 | — |
| `gather_progress.json` | 113,734 | — |

**`fit8_aligned.npy`:**
- Frame-major, cell fastest (per `gather_meta.json`; 200,000 frames from 2,023 stems).
- **Not L2-normalized** (first row norms 2.67, 1.10, 1.18).
- Written by `GP/s35_region_axes.py:cmd_gather` (L578–647) from the sample sidecar's `aligned` tensor.
- **`fit8_raw.npy` (written by that same function at L619) is absent.**

**`frames.parquet`:**
- 200,000 rows, 1 row group.
- Columns: `uid` (sample_key`::`image_type), `stem`, `row`, `source`, `image_type`, `lv95_easting`, `lv95_northing`, `block5km`, `block500m`, `cls00`…`cls29` (float).
- **No `global_index` column.** To get the global row, use `layout.parts[stem].row_start + row` (as the qualification script does at L19–20).

---

## H. CLS stores and the "reviewed wholly admissible" population

**A full, identity-aligned ViT-L CLS store exists:**
- **`GP/outputs_v2_vitl/embeddings_normed.mmap`:** raw memmap, `(16576564,1024) float16`. L2-normed. Has 80,294 zero-norm rows. Global row order is attested in `V2_ALIGNMENT_ATTESTED.marker` (built by `OO/build_vitl_variant.py`).
- **`GP/outputs_v2_vitl/cls_gather/cls_raw_by_7b_row.f16.mmap`:** raw CLS, same shape. `present.npy` is `(16576564,) bool`; `gather_report.json` shows 2,028 files and 0 key mismatches.
- **`cls_gather/global_by_7b_row.f16.mmap`:** 2048-d DINO.txt global vectors (`GP/s42_dinotxt_atom_pass.py` L9–11, L69). Paired with `present_global.npy`.
- `cls00..29` and `cls_scores_partial.npy` hold only the 30 PCA columns.

**"Reviewed wholly admissible population": no defined file or list exists.**
- The phrase appears only in the design at L254 and in user scope statements at `v2/DECISIONS.md` L648 and `v2/CAMPAIGN_STATUS.md` L954.
- The nearest existing sets, none labelled as reviewed-admissible:
  1. Mask intact rows (`retained_regions==64`): 3,280,284 rows, not reviewed.
  2. `GP/outputs_v2_vitl_regionfirst_f3_intact_20260925/eligible.npy`: `(1000000,) bool` with 627,521 true. Explicitly "not certified exterior"; a 160-photo audit found at least 9 inadequate (`v2/RESULTS.md` L2785–2840).
  3. `/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/exterior_v1_existing/{prepared.json,views.parquet}`: 24,881 whole views with all 64 cells retained.
  4. `…/exterior_mask_v1_20260925/validation/selected.parquet`: 80 audit photos.

**Explicitly absent:**
- A per-row parent/sequence/duplicate identity for all rows.
- `fit8_raw.npy`.
- `.marker` files in the mask directory.
- Corpus codes for seeds s1/s2.
- A sequence-id column in the manifest.
- `global_index` in `frames.parquet`.
