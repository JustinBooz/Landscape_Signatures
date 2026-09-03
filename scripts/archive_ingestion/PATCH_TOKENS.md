# Layered PATCH-TOKEN persistence (v2 extraction contract, WS-E)

**User decision (2026-07-16): persist patch tokens, as many as feasible.** The v2 re-extract is
a ~17–18 GPU-day, run-once campaign; without token persistence, any future sub-image question
(region-level structure, dense probing, localization of a signature *within* the frame) would
force a full re-forward. This contract captures token-level structure in layers, sized so
Layer A is affordable on EVERY image.

Shared implementation: `scripts/archive_ingestion/patch_token_layers.py` (pure torch/numpy;
`--selftest` runs the synthetic-tensor unit tests). Wired into all three v2 extractors:
`extract_7b_embeddings.py`, `extract_aim_embeddings.py`, `extract_vjepa2_embeddings.py`.

## Layers

| layer | coverage | content | per-image size | file (per shard) |
|---|---|---|---|---|
| **A** | **ALL images** | final token grid → **4×4 = 16 region tokens** (equal-block spatial average) → **256-D** fixed-seed sparse projection → **fp16** | **8,192 B** | `<stem>.patch16x256.pt` |
| **B** | stratified sample (uid list) | **FULL token grid** at 256-D (same projection), fp16 | 7B 524 kB · AIM 131 kB · V-JEPA2 295 kB | `<stem>.patchfull256.pt` |
| **C** | — | **NOT built** (post-validation decision) | — | — |

`<stem>` is the embedding `.pt` stem (parent-prefixed `v2_shard_key` in `--v2`), so sidecars sit
next to their embedding shard.

## Token source per backbone (the layer the tokens are read from)

| backbone | source tokens | grid |
|---|---|---|
| DINOv3-7B @518 | **final-norm patch tokens** (`forward_features()["x_norm_patchtokens"]`) — CLS + register tokens **excluded** | 32×32 = 1024 × 4096-D |
| AIM-7B @224 | **per-token mean over the SAME registered readout window, trunk blocks 14–19** (pre-`post_trunk_norm`; AIM has no CLS — tokens must come from the readout window, not another layer). `--pool-blocks last` → post-norm final-block tokens | 16×16 = 256 × 4096-D |
| V-JEPA 2.1 @384 | **final image-path tokens** (`patch_embed_img` + `img_mod_embed`, T = 1 — the same `(B, 576, 1664)` tensor the embedding mean-pools) | 24×24 = 576 × 1664-D |

All three grids divide evenly into 4×4 equal blocks (8×8 / 4×4 / 6×6 token blocks). Regions are
row-major: region `r = 4*i + j` covers grid-row block `i`, grid-col block `j` (top-left → bottom-right).
Pooling accumulates in f32; **pooling + projection run ON the GPU before the `.cpu()` transfer**,
so only 16×256 fp16 rows (plus Layer B members) cross the bus.

## Fixed-seed sparse random projection (one matrix per backbone)

Very sparse random projection (Li, Hastie & Church 2006): `s = sqrt(dim_in)`,
`P_ij = sqrt(s/dim_out) · m_ij`, `m_ij ∈ {+1, 0, −1}` with probabilities
`{1/(2s), 1−1/s, 1/(2s)}`, drawn in ONE uniform stream from `numpy.random.default_rng(seed=0)`
(PCG64). This preserves norms in expectation (`E‖xP‖² = ‖x‖²`) and, per Johnson–Lindenstrauss,
keeps pairwise distances within `ε ≈ sqrt(8 ln N / k)` — at `k = 256` that is ~30% distortion
even for N ~ 10⁹ token vectors, ample for region-level clustering/probing while cutting 7B token
storage 16× (4096 → 256). Values are small (unit-norm-scale), far inside fp16 range.

- **Artifact:** `patch_projection_d{dim_in}_k256_seed0.npz` saved into each output dir (keys:
  `P` float32 `(dim_in, 256)`, `meta` = JSON bytes incl. sha1 + numpy version). **The artifact is
  authoritative**: an existing artifact is sha1-verified against the regenerated matrix and a
  mismatch is a hard error (never silently regenerated/overwritten). 7B and AIM share `dim_in=4096`
  so their artifacts are byte-identical — same recipe, unrelated spaces; disambiguate by output dir.
- Application dtype: tokens → f32 → matmul → fp16. Determinism of the recipe (incl. across
  processes) is verified by `--selftest`.

## Gating

- `PATCH_TOKENS` env: unset ⇒ **DEFAULT ON in `--v2` mode, OFF in legacy/v1** (a bare v1
  invocation is byte-identical — no new forward path, no sidecars, no artifacts). `1`/`0`
  force on/off. The gate + contract are recorded in the `--v2` run manifest
  (`extra.patch_tokens`).
- `PATCH_FULL_SAMPLE=<path>` enables Layer B: a text file, one uid per line,
  **`<sample_key>::<image_type>`** (`image_type ∈ {img1, img2, img}`); `#` comments and blank
  lines ignored. Membership is checked **per image by uid — NEVER by row position** (the F8
  lesson). A bare global-index list is refused; translate index lists to uids via the manifest
  first. **Default: off until the stratified sample list exists.**
- AIM only: patch persistence is force-disabled under `--pooling attentive` (IN-1k label-trained
  diagnostic readout — must not produce study artifacts).

## File formats

`<stem>.patch16x256.pt` (Layer A): `{layer:"A", tokens: fp16 (N,16,256), grid_pooled:[4,4],
grid_native:[H,W], proj:{recipe,dim_in,dim_out,seed,sha1,…}, sample_keys:[N], image_type:[N],
token_source, backbone, row_contract}` — **row i corresponds to row i of the embedding `.pt`
(same order)**; the embedded keys/types make every sidecar self-describing and the alignment
independently checkable.

`<stem>.patchfull256.pt` (Layer B): `{layer:"B", tokens: fp16 (M,n_tokens,256), uids:[M],
sample_keys:[M], image_type:[M], grid_native, proj, uid_list, …}` — explicit uid index; only
sampled members, in shard row order.

Each sidecar has a `.rows.json` companion (`rows`, `proj_sha1`), written AFTER the atomic
rename — the same convention as the embedding fingerprint sidecars.

## Atomicity / resume / failure semantics

- Writes are atomic (`.tmp` + `os.replace`), mirroring the embedding `.pt` convention.
- **Resume:** a sidecar whose `.rows.json` matches (row count AND projection sha1) is kept, not
  rewritten; mismatch ⇒ rewritten from the fresh rows.
- Sidecars are written **only on paths where the embedding `.pt` survives as `.pt`** — never for
  `.pt.partial` or failed shards — so sidecar rows always describe published embedding rows.
- A sidecar write failure never fails the shard (the embeddings are valid): it is logged, and the
  hole is countable (below).
- A shard whose `.pt` predates patch persistence is **not re-forwarded**; the extractor logs the
  count of such holes at startup. To backfill, quarantine the `.pt` (`→ .pt.stale`) so the normal
  resume re-extracts it.

Verification one-liner (holes per output dir):
```bash
comm -23 <(ls OUT/*.pt | sed 's/\.pt$//' | sort) \
         <(ls OUT/*.patch16x256.pt 2>/dev/null | sed 's/\.patch16x256\.pt$//' | sort)
```

## Storage at the committed ~13.8M scale

- **Layer A:** 8,192 B/img → **~113 GB per backbone, ~339 GB for the trio** (payload; string
  keys add ~1%). Same order as one fp16 4096-D embedding copy.
- **Layer B:** per 100k sampled images: 7B ~52 GB · AIM ~13 GB · V-JEPA2 ~30 GB (~95 GB trio).
  Sample size/strata are an open decision — Layer B stays off until the list is committed.
- Per-shard accounting is printed at every sidecar write (`[patch] <stem>: layerA … GB @13.8M`).

NOTE the §4/D14 storage budget (`v2/PROGRAM_SPEC.md`) does not yet include the ~339 GB Layer A
line; against the measured ~1.15 TB free root this needs the same reclaim/stream-and-delete
arithmetic as the expansion (see WSC_FEASIBILITY §3.3). Flagged as an open item — not silently
absorbed here.

## Open items

1. **Layer B sample list** — stratified uid list (design + commit), then set `PATCH_FULL_SAMPLE`.
2. **Storage-budget amendment** — fold Layer A (~339 GB trio) into the D14 allocation before M1.
3. **Layer C** — post-validation decision (not built).
4. **7B forward under patch mode** — the compiled callable becomes `forward_features` (CLS +
   tokens from ONE forward; the hub `forward` returns the same CLS through an `Identity` head).
   Validate cosine vs the plain compiled forward during the first live shard (expected ≥ eager
   compile tolerance, cos ≥ 0.999).
5. **Prereg** — the two draft lines in `v2/PREREG_AMENDMENTS_DRAFTS.md` (Layer A/B contract;
   projection recipe) await review/adoption into `PREREG_AMENDMENTS.md`.
